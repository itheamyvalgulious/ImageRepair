#!/bin/bash
# Per-branch orchestrator: acquire GPU session, bootstrap VM, push code + base checkpoint,
# launch training (nohup OS process), keepalive via 50s heartbeat cells, periodic resume backup,
# crash/session-loss recovery. Detached-safe (setsid).
#
# Usage: run_branch.sh <session> <stage>   e.g. run_branch.sh ir-grpo-kl 2b_kl
set -u -o pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE

SESSION="${1:?session name required}"
STAGE="${2:?stage required: 2b_kl|2b_nokl|2c|eval}"
PROJ_DIR="${PROJ_DIR:-$HOME/projects/ImageRepair}"
COLAB="${COLAB:-$PROJ_DIR/colab_wrap.sh}"
STATE_DIR="${STATE_DIR:-/tmp/imagerepair_colab}"
REMOTE=/content/work
BRANCH_DIR="$STATE_DIR/branch_${SESSION}"
STOPFILE="$STATE_DIR/STOP_${SESSION}"
LOG="$BRANCH_DIR/run_branch.log"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$BRANCH_DIR"

log(){ echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; echo "[${SESSION}] $*"; }

RSYNC_SSH="ssh -o ConnectTimeout=25 -o ServerAliveInterval=20 -o ServerAliveCountMax=3"

session_alive(){
    "$COLAB" status -s "$SESSION" 2>/dev/null | grep -q "Status:"
}

wait_ready(){
    # Wait until acquire_gpu.sh reports this session READY
    for _ in $(seq 1 240); do
        [ -f "$STOPFILE" ] && return 1
        if [ -f "$STATE_DIR/READY_${SESSION}" ]; then return 0; fi
        sleep 15
    done
    return 1
}

train_args(){
    case "$STAGE" in
        2b_kl)   echo "--only-stage 2b_kl --grpo-iters 150 --gan-iters 600" ;;
        2b_nokl) echo "--only-stage 2b_nokl --grpo-iters 150 --gan-iters 600" ;;
        2c)      echo "--only-stage 2c --grpo-iters 150 --gan-iters 600" ;;
        eval)    echo "--only-stage eval --grpo-iters 150 --gan-iters 600" ;;
    esac
}

train_done_marker(){
    case "$STAGE" in
        eval) echo "Milestone 2 complete" ;;
        *)    echo "[M2] Finished stage ${STAGE}" ;;
    esac
}

push_launcher(){
    timeout 60 rsync -a -e "$RSYNC_SSH" \
        "$PROJ_DIR/colab_ops/launch_train.sh" "colab-${SESSION}:$REMOTE/colab/launch_train.sh" >> "$LOG" 2>&1
}

launch_training(){
    push_launcher
    if [ "${IR_BRANCH_NO_CKPT:-0}" = "1" ]; then ENVP="IR_NO_CKPT=1"; else ENVP=""; fi
    ssh "colab-${SESSION}" "bash $REMOTE/colab/launch_train.sh '--device cuda $(train_args)' '$ENVP'" >> "$LOG" 2>&1
    log "training launch command sent"
}

backup_pull(){
    # Mid-training backup of resume/final checkpoints (atomic_save makes partial reads impossible).
    # Exclude the static base weights (s2a/celeba) — they are already local.
    local dest="$BRANCH_DIR/backup_ckpt"
    mkdir -p "$dest"
    timeout 3000 rsync -a --partial-dir=.rsync-partial -e "$RSYNC_SSH" \
        --exclude 'celeba256_250000.pt' --exclude 'bridge_flow_s2a.pt' --exclude '*.tmp' \
        "colab-${SESSION}:$REMOTE/code/checkpoints/" "$dest/" >> "$BRANCH_DIR/backup.log" 2>&1
    log "backup pull rc=$? ($(ls "$dest" 2>/dev/null | tr '\n' ' '))"
    if [ "$STAGE" = "eval" ]; then
        timeout 600 rsync -a --partial-dir=.rsync-partial -e "$RSYNC_SSH" \
            "colab-${SESSION}:$REMOTE/code/results/" "$BRANCH_DIR/results/" >> "$BRANCH_DIR/backup.log" 2>&1
        timeout 600 rsync -a --partial-dir=.rsync-partial -e "$RSYNC_SSH" \
            "colab-${SESSION}:$REMOTE/code/figures/" "$BRANCH_DIR/figures/" >> "$BRANCH_DIR/backup.log" 2>&1
        log "eval results/figures pulled: $(ls "$BRANCH_DIR/results" "$BRANCH_DIR/figures" 2>/dev/null | tr '\n' ' ')"
    fi
}

push_code_and_assets(){
    # 1. project code (small)
    ssh "colab-${SESSION}" "mkdir -p $REMOTE/code $REMOTE/colab" >> "$LOG" 2>&1 || return 1
    timeout 600 rsync -a --delete --partial-dir=.rsync-partial -e "$RSYNC_SSH" \
        --exclude '__pycache__' --exclude '*.tmp' \
        "$PROJ_DIR/configs" "$PROJ_DIR/core" "$PROJ_DIR/scripts" "$PROJ_DIR/tests" \
        "colab-${SESSION}:$REMOTE/code/" >> "$LOG" 2>&1 || return 1

    # 2. bootstrap + heartbeat scripts
    timeout 120 rsync -a -e "$RSYNC_SSH" \
        "$PROJ_DIR/colab_ops/env_bootstrap.sh" "$PROJ_DIR/colab_ops/hb_train.py" "$PROJ_DIR/colab_ops/launch_train.sh" \
        "colab-${SESSION}:$REMOTE/colab/" >> "$LOG" 2>&1 || return 1

    # 3. base checkpoints (only those missing remotely)
    local need_s2a need_ddpm
    need_s2a=$(ssh "colab-${SESSION}" "test -f $REMOTE/code/checkpoints/bridge_flow_s2a.pt && echo no || echo yes" 2>/dev/null)
    need_ddpm=$(ssh "colab-${SESSION}" "test -f $REMOTE/code/checkpoints/celeba256_250000.pt && echo no || echo yes" 2>/dev/null)
    ssh "colab-${SESSION}" "mkdir -p $REMOTE/code/checkpoints" >> "$LOG" 2>&1
    if [ "$need_s2a" = "yes" ]; then
        log "uploading bridge_flow_s2a.pt (2.1GB)..."
        for att in 1 2 3 4 5 6; do
            timeout 5400 rsync -a --partial-dir=.rsync-partial -e "$RSYNC_SSH" \
                "$PROJ_DIR/colab_out/checkpoints/bridge_flow_s2a.pt" \
                "colab-${SESSION}:$REMOTE/code/checkpoints/bridge_flow_s2a.pt" >> "$LOG" 2>&1 && break
            log "s2a upload attempt $att failed; sleep 15"; sleep 15
        done
        ssh "colab-${SESSION}" "test -f $REMOTE/code/checkpoints/bridge_flow_s2a.pt" 2>/dev/null || { log "ERROR: s2a upload failed"; return 1; }
    fi
    if [ "$need_ddpm" = "yes" ]; then
        # Prefer fast VM-side gdown; check after bootstrap finishes. If still missing, upload from local.
        log "waiting for VM-side gdown of celeba256_250000.pt (up to 10 min)..."
        local ok=no
        for _ in $(seq 1 40); do
            R=$(ssh "colab-${SESSION}" "test -f $REMOTE/code/checkpoints/celeba256_250000.pt && echo yes || echo no" 2>/dev/null)
            if [ "$R" = "yes" ]; then ok=yes; break; fi
            sleep 15
        done
        if [ "$ok" != "yes" ]; then
            log "gdown did not produce celeba256_250000.pt; uploading from local (2.1GB)..."
            for att in 1 2 3 4 5 6; do
                timeout 5400 rsync -a --partial-dir=.rsync-partial -e "$RSYNC_SSH" \
                    "$PROJ_DIR/colab_out/checkpoints/celeba256_250000.pt" \
                    "colab-${SESSION}:$REMOTE/code/checkpoints/celeba256_250000.pt" >> "$LOG" 2>&1 && break
                log "ddpm upload attempt $att failed; sleep 15"; sleep 15
            done
        fi
        ssh "colab-${SESSION}" "test -f $REMOTE/code/checkpoints/celeba256_250000.pt" 2>/dev/null || { log "ERROR: ddpm ckpt missing"; return 1; }
    fi

    # 4. extra eval checkpoints (eval branch only): trained models pulled locally
    if [ "$STAGE" = "eval" ]; then
        for f in bridge_flow_grpo.pt bridge_flow_grpo_nokl.pt bridge_flow_arcface_gan.pt; do
            R=$(ssh "colab-${SESSION}" "test -f $REMOTE/code/checkpoints/$f && echo yes || echo no" 2>/dev/null)
            if [ "$R" != "yes" ]; then
                log "uploading $f for eval..."
                for att in 1 2 3 4 5 6; do
                    timeout 5400 rsync -a --partial-dir=.rsync-partial -e "$RSYNC_SSH" \
                        "$BRANCH_DIR/eval_ckpt/$f" \
                        "colab-${SESSION}:$REMOTE/code/checkpoints/$f" >> "$LOG" 2>&1 && break
                    log "$f upload attempt $att failed; sleep 15"; sleep 15
                done
                ssh "colab-${SESSION}" "test -f $REMOTE/code/checkpoints/$f" 2>/dev/null || { log "ERROR: $f upload failed"; return 1; }
            fi
        done
    fi

    # 5. restore resume checkpoints from local backup (session was rebuilt mid-training)
    if [ -d "$BRANCH_DIR/backup_ckpt" ]; then
        case "$STAGE" in
            2b_kl)   RES=bridge_flow_grpo_resume.pt ;;
            2b_nokl) RES=bridge_flow_grpo_nokl_resume.pt ;;
            2c)      RES=bridge_flow_arcface_gan_resume.pt ;;
            *)       RES="" ;;
        esac
        if [ -n "$RES" ] && [ -f "$BRANCH_DIR/backup_ckpt/$RES" ]; then
            R=$(ssh "colab-${SESSION}" "test -f $REMOTE/code/checkpoints/$RES && echo yes || echo no" 2>/dev/null)
            if [ "$R" != "yes" ]; then
                log "restoring $RES from local backup..."
                timeout 5400 rsync -a --partial-dir=.rsync-partial -e "$RSYNC_SSH" \
                    "$BRANCH_DIR/backup_ckpt/$RES" \
                    "colab-${SESSION}:$REMOTE/code/checkpoints/$RES" >> "$LOG" 2>&1 || true
            fi
        fi
    fi
    return 0
}

bootstrap_and_launch(){
    # env bootstrap (idempotent) — runs as OS process, then wait for ENV_READY
    ssh "colab-${SESSION}" "chmod +x $REMOTE/colab/env_bootstrap.sh; (pgrep -f env_bootstrap.sh >/dev/null) || (nohup bash $REMOTE/colab/env_bootstrap.sh >/dev/null 2>&1 &)" >> "$LOG" 2>&1
    for _ in $(seq 1 120); do
        R=$(ssh "colab-${SESSION}" "grep -c ENV_READY $REMOTE/env_bootstrap.log 2>/dev/null || echo 0" 2>/dev/null)
        [ "${R:-0}" -ge 1 ] 2>/dev/null && break
        sleep 15
    done
    # training launch (only if not already running / finished)
    push_launcher
    if [ "${IR_BRANCH_NO_CKPT:-0}" = "1" ]; then ENVP="IR_NO_CKPT=1"; else ENVP=""; fi
    ssh "colab-${SESSION}" "bash $REMOTE/colab/launch_train.sh '--device cuda $(train_args)' '$ENVP'" >> "$LOG" 2>&1
    log "bootstrap + launch sequence done"
}

# ---------------- heartbeat loop (kernel-busy keepalive, 50s short cells) ----------------
heartbeat_loop(){
    while [ ! -f "$STOPFILE" ]; do
        timeout 120 "$COLAB" exec -s "$SESSION" --timeout 90 -f "$PROJ_DIR/colab_ops/hb_train.py" >> "$BRANCH_DIR/hb.log" 2>&1
        sleep 10
    done
}

# ---------------- main flow ----------------
log "run_branch started session=$SESSION stage=$STAGE"
heartbeat_loop &
HB_PID=$!
log "heartbeat loop started pid=$HB_PID"

if ! wait_ready; then
    log "ERROR: session never became ready"; exit 1
fi
GPU=$(grep '^GPU=' "$STATE_DIR/READY_${SESSION}" | head -1 | cut -d= -f2)
log "session ready GPU=$GPU"

# initial push + launch (retry loop: transient SSLEOFError is common)
BOOTSTRAPPED=0
for att in 1 2 3 4 5; do
    if push_code_and_assets && bootstrap_and_launch; then
        BOOTSTRAPPED=1
        log "bootstrap+launch complete (attempt $att)"
        break
    fi
    log "push/launch attempt $att failed; retry in 30s"
    sleep 30
done

# watchdog loop
LAST_BACKUP=0
while [ ! -f "$STOPFILE" ]; do
    sleep 60

    # if initial bootstrap never succeeded, keep retrying it
    if [ "$BOOTSTRAPPED" = "0" ]; then
        if push_code_and_assets && bootstrap_and_launch; then
            BOOTSTRAPPED=1
            log "bootstrap+launch complete (watchdog retry)"
        else
            log "bootstrap retry failed; will retry again in 60s"
            continue
        fi
    fi

    # training finished?
    TAILCHK=$(ssh -o ConnectTimeout=15 "colab-${SESSION}" "grep -a -m1 '$(train_done_marker)' $REMOTE/train_branch.log 2>/dev/null | head -c 200" 2>/dev/null)
    if [ -n "$TAILCHK" ]; then
        log "TRAINING DONE detected: $TAILCHK"
        touch "$BRANCH_DIR/TRAIN_DONE"
        backup_pull
        touch "$BRANCH_DIR/ALL_DONE"
        exit 0
    fi

    # crash detection: no trainer process while session alive
    if session_alive; then
        NPROC=$(ssh -o ConnectTimeout=15 "colab-${SESSION}" "pgrep -fc 'python3 scripts/run_milestone2[.]py' 2>/dev/null || echo 0" 2>/dev/null)
        NPROC="${NPROC:-0}"
        if [ "$NPROC" = "0" ]; then
            NOW=$(date +%s)
            LAST_CRASH=$(cat "$BRANCH_DIR/last_crash" 2>/dev/null || echo 0)
            if [ $((NOW - LAST_CRASH)) -gt 120 ]; then
                # grace period: could be inside bootstrap or between launch attempts
                ENVOK=$(ssh -o ConnectTimeout=15 "colab-${SESSION}" "grep -c ENV_READY $REMOTE/env_bootstrap.log 2>/dev/null || echo 0" 2>/dev/null)
                if [ "${ENVOK:-0}" -ge 1 ] 2>/dev/null; then
                    log "WARN: trainer not running though env ready — checking log tail and relaunching"
                    ssh -o ConnectTimeout=15 "colab-${SESSION}" "tail -5 $REMOTE/train_branch.log 2>/dev/null" >> "$LOG" 2>&1
                    echo "$NOW" > "$BRANCH_DIR/last_crash"
                    launch_training
                fi
            fi
        else
            rm -f "$BRANCH_DIR/last_crash"
        fi

        # periodic backup every 40 min (each resume pull is ~6.6GB over a thin uplink)
        NOW=$(date +%s)
        if [ $((NOW - LAST_BACKUP)) -gt 2400 ]; then
            backup_pull
            LAST_BACKUP=$NOW
        fi
    else
        # session lost — re-acquire and rebuild
        log "SESSION LOST — re-acquiring GPU"
        rm -f "$STATE_DIR/READY_${SESSION}"
        setsid nohup bash "$PROJ_DIR/colab_ops/acquire_gpu.sh" "$SESSION" >/dev/null 2>&1 &
        if wait_ready; then
            log "session re-acquired — re-pushing and resuming"
            push_code_and_assets && bootstrap_and_launch || log "ERROR in re-push/resume"
        else
            log "ERROR: re-acquire failed"
        fi
    fi
done
log "STOP file found — exiting"
