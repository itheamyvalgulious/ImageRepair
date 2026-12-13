#!/bin/bash
# Migration orchestrator: when ir-gan (A100) finishes 2C training —
#   1. pull final bridge_flow_arcface_gan.pt locally + testzip verify
#   2. stop ir-gan session, stop kl training on ir-grpo-kl (frees quota; L4 run was 6x too slow)
#   3. acquire A100 (or L4 fallback) as ir-grpo-kl2
#   4. run_branch ir-grpo-kl2 2b_kl with IR_NO_CKPT=1 (no recompute on 40GB)
#   5. queue_nokl picks up the freed slot logic when kl2 finishes
set -u -o pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE

PROJ_DIR="${PROJ_DIR:-$HOME/projects/ImageRepair}"
COLAB="${COLAB:-$PROJ_DIR/colab_wrap.sh}"
STATE_DIR="${STATE_DIR:-/tmp/imagerepair_colab}"
LOG="$STATE_DIR/migrate_kl.log"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$STATE_DIR" "$PROJ_DIR/colab_out/checkpoints_v2"

log(){ echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; echo "[migrate] $*"; }

log "migration watcher started"

# 1. wait for 2C completion
while [ ! -f "$STATE_DIR/branch_ir-gan/TRAIN_DONE" ]; do
    sleep 60
done
log "2C TRAIN_DONE detected"

# 2. pull final GAN checkpoint (backup already pulled by run_branch into backup_ckpt)
SRC="$STATE_DIR/branch_ir-gan/backup_ckpt/bridge_flow_arcface_gan.pt"
DEST="$PROJ_DIR/colab_out/checkpoints/bridge_flow_arcface_gan.pt"
for att in 1 2 3 4 5 6; do
    [ -f "$SRC" ] && break
    log "gan ckpt not yet in backup (attempt $att); direct rsync pull"
    timeout 3000 rsync -a --partial-dir=.rsync-partial -e "ssh -o ConnectTimeout=25 -o ServerAliveInterval=20" \
        "colab-ir-gan:/content/work/code/checkpoints/bridge_flow_arcface_gan.pt" "$SRC" >> "$LOG" 2>&1
    sleep 10
done

if [ -f "$SRC" ]; then
    if python3 -c "import zipfile,sys; sys.exit(0 if zipfile.ZipFile('$SRC').testzip() is None else 1)" 2>/dev/null; then
        cp "$SRC" "$DEST"
        python3 -c "import zipfile,sys; sys.exit(0 if zipfile.ZipFile('$DEST').testzip() is None else 1)" && \
            log "VERIFIED bridge_flow_arcface_gan.pt -> $DEST" || log "ERROR: copied ckpt corrupt!"
    else
        log "ERROR: pulled gan ckpt failed testzip; will retry direct pull in eval phase"
    fi
else
    log "ERROR: could not pull gan ckpt"
fi

# also grab the training log for the report
timeout 120 rsync -a -e ssh "colab-ir-gan:/content/work/train_branch.log" "$STATE_DIR/branch_ir-gan/train_2c_final.log" >> "$LOG" 2>&1 || true

# 3. stop ir-gan + kill kl-on-L4
"$COLAB" stop -s ir-gan >> "$LOG" 2>&1 || true
log "ir-gan stopped"
touch "$STATE_DIR/STOP_ir-gan" 2>/dev/null || true
ssh -o ConnectTimeout=15 colab-ir-grpo-kl "pkill -f 'run_milestone2[.]py'" >> "$LOG" 2>&1 || true
log "kl-on-L4 trainer killed"

# 4. acquire ir-grpo-kl2
bash "$PROJ_DIR/colab_ops/acquire_gpu.sh" ir-grpo-kl2
if ! grep -q '^GPU=' "$STATE_DIR/READY_ir-grpo-kl2" 2>/dev/null || grep -q '^GPU=FAILED' "$STATE_DIR/READY_ir-grpo-kl2"; then
    log "ERROR: could not acquire ir-grpo-kl2"
    exit 1
fi
GPU=$(grep '^GPU=' "$STATE_DIR/READY_ir-grpo-kl2" | head -1 | cut -d= -f2)
log "acquired ir-grpo-kl2 GPU=$GPU"

# 5. launch the kl branch on the new session (no-checkpoint mode on A100)
if [ "$GPU" = "A100" ] || [ "$GPU" = "H100" ]; then
    export IR_BRANCH_NO_CKPT=1
fi
setsid nohup env IR_BRANCH_NO_CKPT="${IR_BRANCH_NO_CKPT:-0}" bash "$PROJ_DIR/colab_ops/run_branch.sh" ir-grpo-kl2 2b_kl \
    > "$STATE_DIR/run_branch_ir-grpo-kl2.out" 2>&1 < /dev/null &
log "run_branch ir-grpo-kl2 launched pid $! (IR_BRANCH_NO_CKPT=${IR_BRANCH_NO_CKPT:-0})"
log "migration complete"
