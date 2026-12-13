#!/bin/bash
# Queue watcher: wait until a training slot frees up (ir-gan or ir-grpo-kl finishes),
# then acquire ir-grpo-nokl and launch its branch runner.
set -u -o pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE

PROJ_DIR="${PROJ_DIR:-$HOME/projects/ImageRepair}"
STATE_DIR="${STATE_DIR:-/tmp/imagerepair_colab}"
LOG="$STATE_DIR/queue_nokl.log"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$STATE_DIR"

log(){ echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; echo "[queue-nokl] $*"; }

log "queue watcher started"
while :; do
    # Already launched?
    if [ -f "$STATE_DIR/READY_ir-grpo-nokl" ] || pgrep -f "[r]un_branch.sh ir-grpo-nokl" >/dev/null; then
        log "ir-grpo-nokl already running — exiting"
        exit 0
    fi
    # A slot frees when either running branch completes training
    if [ -f "$STATE_DIR/branch_ir-gan/TRAIN_DONE" ] || [ -f "$STATE_DIR/branch_ir-grpo-kl/TRAIN_DONE" ]; then
        log "slot free detected — acquiring ir-grpo-nokl"
        bash "$PROJ_DIR/colab_ops/acquire_gpu.sh" ir-grpo-nokl
        if grep -q '^GPU=\(A100\|L4\|H100\|EXISTING\)' "$STATE_DIR/READY_ir-grpo-nokl" 2>/dev/null; then
            setsid nohup bash "$PROJ_DIR/colab_ops/run_branch.sh" ir-grpo-nokl 2b_nokl \
                > "$STATE_DIR/run_branch_ir-grpo-nokl.out" 2>&1 < /dev/null &
            log "ir-grpo-nokl runner launched pid $!"
            exit 0
        else
            log "acquire failed — retry in 5 min"
            sleep 300
        fi
    fi
    sleep 60
done
