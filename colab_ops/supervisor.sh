#!/bin/bash
# Local watchdog for the ImageRepair Colab training session (SSH-free: uses colab exec/upload/download).
set -u -o pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE

S=${1:-imagerepair-ext}
GPU=${2:-A100}
REMOTE=${REMOTE:-/content/work}
PROJ_DIR=${PROJ_DIR:-$HOME/projects/ImageRepair}
COLAB=${COLAB:-$PROJ_DIR/colab_wrap.sh}
OPS_DIR=${OPS_DIR:-$PROJ_DIR/colab_ops}
LOCAL_OUT=${LOCAL_OUT:-$PROJ_DIR/colab_out}
STATE_DIR=${STATE_DIR:-/tmp/imagerepair_colab}
POLL=${POLL:-300}
STOPFILE=${STOPFILE:-$STATE_DIR/STOP}
WAIT_SCRIPT=${WAIT_SCRIPT:-$OPS_DIR/wait_train.py}
WAIT_LOG=${WAIT_LOG:-$STATE_DIR/wait_train.log}

export PATH=$HOME/.local/bin:$PATH
mkdir -p "$LOCAL_OUT" "$STATE_DIR"

log(){ echo "[sup $(date '+%Y-%m-%d %H:%M:%S')] $*"; }

alive_session(){
    for _ in 1 2 3; do
        if "$COLAB" status -s "$S" 2>/dev/null | grep -q "Status:"; then
            return 0
        fi
        sleep 5
    done
    return 1
}

bootstrap(){
    log "packing code and uploading to $S..."
    tar -czf "$STATE_DIR/code.tar.gz" \
        --exclude='.colab_auth' \
        --exclude='colab_out' \
        --exclude='colab_ops' \
        --exclude='colab_wrap.sh' \
        --exclude='__pycache__' \
        --exclude='.git' \
        -C "$PROJ_DIR" . || return 1

    # Ensure remote directories exist via colab exec
    printf 'import os\nfor d in ["%s/colab", "%s/code", "%s/out"]: os.makedirs(d, exist_ok=True)\nprint("DIRS_OK")\n' \
        "$REMOTE" "$REMOTE" "$REMOTE" | timeout 60 "$COLAB" exec -s "$S" -f /dev/stdin || return 1

    timeout 120 "$COLAB" upload -s "$S" "$STATE_DIR/code.tar.gz" "$REMOTE/code.tar.gz" || return 1
    timeout 60 "$COLAB" upload -s "$S" "$WAIT_SCRIPT" "$REMOTE/colab/wait_train.py" || return 1
    timeout 60 "$COLAB" upload -s "$S" "$OPS_DIR/train_loop.sh" "$REMOTE/colab/train_loop.sh" || return 1

    printf 'import subprocess\nsubprocess.check_call(["tar", "-xzf", "%s/code.tar.gz", "-C", "%s/code"])\nprint("UNPACK_OK")\n' \
        "$REMOTE" "$REMOTE" | timeout 120 "$COLAB" exec -s "$S" -f /dev/stdin || return 1

    if [ "$(ls -A "$LOCAL_OUT" 2>/dev/null | wc -l)" -gt 0 ]; then
        local ssh_ok=0
        for _ in 1 2 3; do
            if timeout 30 ssh -o ConnectTimeout=10 colab-imagerepair 'mkdir -p /content/work/out/results /content/work/out/figures /content/work/out/checkpoints' 2>/dev/null; then
                ssh_ok=1
                break
            fi
            sleep 5
        done
        if [ "$ssh_ok" -ne 1 ]; then
            log "bootstrap error: SSH not reachable to restore outputs"
            return 1
        fi
        local rc=1
        for attempt in 1 2 3; do
            timeout 1800 rsync -a --partial-dir=.rsync-partial --exclude='celeba256_250000.pt' --exclude='m1_ckpt_*.pt' "$LOCAL_OUT/" colab-imagerepair:"$REMOTE/out/" >/dev/null 2>&1
            rc=$?
            log "bootstrap rsync attempt=$attempt rc=$rc"
            [ "$rc" -eq 0 ] && break
            sleep 10
        done
        if [ "$rc" -ne 0 ]; then
            return 1
        fi
        if [ -f "$LOCAL_OUT/results/milestone1_zero_shot.json" ]; then
            timeout 20 ssh -o ConnectTimeout=10 colab-imagerepair 'test -f /content/work/out/results/milestone1_zero_shot.json' 2>/dev/null || {
                log "bootstrap verify failed: milestone1_zero_shot.json missing on remote"
                return 1
            }
        fi
        if [ -f "$LOCAL_OUT/checkpoints/bridge_flow_s2a_resume.pt" ]; then
            timeout 20 ssh -o ConnectTimeout=10 colab-imagerepair 'test -f /content/work/out/checkpoints/bridge_flow_s2a_resume.pt' 2>/dev/null || {
                log "bootstrap verify failed: bridge_flow_s2a_resume.pt missing on remote"
                return 1
            }
        fi
    fi

    log "bootstrap done"
    return 0
}

launch(){
    pkill -f "colab.*exec -s $S --timeout 0 -f .*wait_train.py" 2>/dev/null || true
    nohup bash -c "export PATH=\$HOME/.local/bin:\$PATH; for i in \$(seq 1 999); do [ -f '$STOPFILE' ] && break; $COLAB exec -s $S --timeout 0 -f $WAIT_SCRIPT >> '$WAIT_LOG' 2>&1; echo '[launch] exec exited' \$(date) >> '$WAIT_LOG'; sleep 20; done" >/dev/null 2>&1 &
    log "wait_train anchor launched (pid $!)"
}

pull_outputs(){
    if timeout 30 ssh -o ConnectTimeout=10 colab-imagerepair 'true' 2>/dev/null; then
        timeout 60 rsync -az --partial --exclude='checkpoints/' colab-imagerepair:"$REMOTE/out/" "$LOCAL_OUT"/ >/dev/null 2>&1 || true
        timeout 60 rsync -az --partial colab-imagerepair:"$REMOTE/train.log" "$LOCAL_OUT/train.log" >/dev/null 2>&1 || true
        mkdir -p "$LOCAL_OUT/checkpoints"
        timeout 900 rsync -a --partial --inplace --exclude='celeba256_250000.pt' colab-imagerepair:"$REMOTE/out/checkpoints/" "$LOCAL_OUT/checkpoints/" >/dev/null 2>&1 || true
    else
        timeout 60 "$COLAB" download -s "$S" "$REMOTE/train.log" "$LOCAL_OUT/train.log" >/dev/null 2>&1 || true
        if timeout 180 "$COLAB" download -s "$S" "$REMOTE/out_sync.tar.gz" "$STATE_DIR/out_sync.tar.gz" >/dev/null 2>&1; then
            tar -xzf "$STATE_DIR/out_sync.tar.gz" -C "$LOCAL_OUT" >/dev/null 2>&1 || true
        fi
    fi
}

while :; do
    [ -f "$STOPFILE" ] && { log "STOP file found, exiting"; exit 0; }

    if ! alive_session; then
        created=0
        for try_gpu in A100 H100 G4 L4; do
            log "session $S not active — creating --gpu $try_gpu"
            if COLAB_CLI_ASSIGN_RETRIES=1 timeout 150 "$COLAB" new -s "$S" --gpu "$try_gpu" 2>&1 | tee -a "$STATE_DIR/create.log"; then
                created=1
                break
            else
                log "$try_gpu create failed; trying next GPU"
            fi
        done
        if [ "$created" -eq 0 ]; then
            log "all high-tier GPU creates failed; retry in 60s"; sleep 60; continue
        fi
        touch "$STATE_DIR/NEEDS_BOOTSTRAP"
        sleep 10
    fi

    if [ -f "$STATE_DIR/NEEDS_BOOTSTRAP" ]; then
        if bootstrap; then
            rm -f "$STATE_DIR/NEEDS_BOOTSTRAP"
            launch
            sleep 30; continue
        else
            log "bootstrap failed; will retry in 30s"
            sleep 30; continue
        fi
    fi

    if ! pgrep -f "colab.*exec -s $S --timeout 0 -f .*wait_train.py" >/dev/null; then
        log "wait_train anchor not running — launching"
        launch
    elif [ -f "$WAIT_LOG" ] && [ -n "$(find "$WAIT_LOG" -mmin +10 2>/dev/null)" ]; then
        log "wait_train anchor stale (>10m no log output) — restarting kernel & anchor"
        "$COLAB" restart-kernel -s "$S" >/dev/null 2>&1 || true
        launch
    fi

    pull_outputs
    if [ -f "$LOCAL_OUT/train.log" ] && grep -q 'train_loop finished' "$LOCAL_OUT/train.log" 2>/dev/null; then
        log "TRAINING FINISHED — final pull"
        pull_outputs
        touch "$STATE_DIR/TRAINING_DONE"
        exit 0
    fi
    sleep "$POLL"
done
