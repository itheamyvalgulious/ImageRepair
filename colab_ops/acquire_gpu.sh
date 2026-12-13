#!/bin/bash
# Acquire one GPU session for a training branch: probe A100 a few rounds, then fall back to L4.
# Usage: acquire_gpu.sh <session-name>
# Writes /tmp/imagerepair_colab/READY_<session> with GPU=... on success.
set -u -o pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE

SESSION="$1"
PROJ_DIR="${PROJ_DIR:-$HOME/projects/ImageRepair}"
COLAB="${COLAB:-$PROJ_DIR/colab_wrap.sh}"
STATE_DIR="${STATE_DIR:-/tmp/imagerepair_colab}"
SSH_CFG="$HOME/.ssh/config"
LOG="$STATE_DIR/acquire_${SESSION}.log"
mkdir -p "$STATE_DIR"

log(){ echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }

ensure_ssh_host() {
    if ! grep -q "^Host colab-${SESSION}\b" "$SSH_CFG" 2>/dev/null; then
        cat >> "$SSH_CFG" <<EOF

Host colab-${SESSION}
    User root
    ProxyCommand ${COLAB} ssh --proxy-mode -s ${SESSION}
    StrictHostKeyChecking no
    UserKnownHostsFile /dev/null
EOF
    fi
}

# If already active, adopt it
EXISTING=$("$COLAB" status -s "$SESSION" 2>/dev/null || true)
if echo "$EXISTING" | grep -q "Status:"; then
    log "session $SESSION already active"
    ensure_ssh_host
    echo -e "GPU=EXISTING\nSESSION=$SESSION\n$EXISTING" > "$STATE_DIR/READY_${SESSION}"
    exit 0
fi

for round in 1 2 3 4 5 6; do
    for GPU in A100 L4; do
        # A100 gets 2 quick attempts per round; L4 fallback every round after round 2
        if [ "$GPU" = "L4" ] && [ "$round" -lt 3 ]; then continue; fi
        log "round=$round probing $GPU for $SESSION"
        OUT=$(COLAB_CLI_ASSIGN_RETRIES=1 timeout 150 "$COLAB" new -s "$SESSION" --gpu "$GPU" 2>&1)
        RC=$?
        if [ "$RC" -eq 0 ]; then
            log "ACQUIRED $GPU on $SESSION"
            ensure_ssh_host
            sleep 5
            STATUS_OUT=$("$COLAB" status -s "$SESSION" 2>&1 || true)
            echo -e "GPU=$GPU\nSESSION=$SESSION\n$STATUS_OUT" > "$STATE_DIR/READY_${SESSION}"
            exit 0
        fi
        BRIEF=$(echo "$OUT" | tr '\n' ' ' | sed 's/  */ /g' | tail -c 300)
        log "round=$round $GPU failed rc=$RC: $BRIEF"
        sleep 15
    done
    sleep 45
done
log "FAILED to acquire any GPU for $SESSION"
echo "GPU=FAILED" > "$STATE_DIR/READY_${SESSION}"
exit 1
