#!/bin/bash
# Real-time A100/H100 capacity hunter for ImageRepair (zero CU cost when 503).
set -u -o pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE

SESSION="${1:-imagerepair-a100}"
SSH_HOST="colab-${SESSION}"
PROJ_DIR="${PROJ_DIR:-$HOME/projects/ImageRepair}"
COLAB="${COLAB:-$PROJ_DIR/colab_wrap.sh}"
STATE_DIR="${STATE_DIR:-/tmp/imagerepair_colab}"
LOG="$STATE_DIR/a100_hunter.log"
READY_FILE="$STATE_DIR/A100_READY"
STOP_FILE="$STATE_DIR/STOP_A100_HUNTER"
SSH_CFG="$HOME/.ssh/config"

export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$STATE_DIR"

log() {
    echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"
}

ensure_ssh_host() {
    if ! grep -q "^Host ${SSH_HOST}\b" "$SSH_CFG" 2>/dev/null; then
        cat >> "$SSH_CFG" <<EOF

Host ${SSH_HOST}
    User root
    ProxyCommand ${COLAB} ssh --proxy-mode -s ${SESSION}
    StrictHostKeyChecking no
    UserKnownHostsFile /dev/null
EOF
    fi
}

ATTEMPT=0
log "a100_hunter started (session=$SESSION, probe_gpus='A100 H100', interval=300s)"

while [ ! -f "$STOP_FILE" ] && [ ! -f "$READY_FILE" ]; do
    ATTEMPT=$((ATTEMPT + 1))

    # If session already exists (e.g., allocated manually or earlier), verify status instead of creating duplicate
    EXISTING=$("$COLAB" status -s "$SESSION" 2>/dev/null || true)
    if echo "$EXISTING" | grep -q "Status:"; then
        log "attempt=$ATTEMPT existing session $SESSION active; writing READY_FILE"
        ensure_ssh_host
        {
            echo "GPU=EXISTING"
            echo "SESSION=$SESSION"
            echo "TIME=$(date -u +%FT%TZ)"
            echo "$EXISTING"
        } > "$READY_FILE"
        break
    fi

    for GPU in A100 H100; do
        [ -f "$STOP_FILE" ] && break 2
        [ -f "$READY_FILE" ] && break 2

        log "attempt=$ATTEMPT probing $GPU for $SESSION..."
        OUT=$(COLAB_CLI_ASSIGN_RETRIES=1 timeout 120 "$COLAB" new -s "$SESSION" --gpu "$GPU" 2>&1)
        RC=$?
        if [ "$RC" -eq 0 ]; then
            log "ACQUIRED $GPU on $SESSION!"
            ensure_ssh_host
            STATUS_OUT=$("$COLAB" status -s "$SESSION" 2>&1 || true)
            {
                echo "GPU=$GPU"
                echo "SESSION=$SESSION"
                echo "TIME=$(date -u +%FT%TZ)"
                echo "$STATUS_OUT"
            } > "$READY_FILE"

            cat > "$STATE_DIR/keepalive_a100.py" <<'PY'
import time
for _ in range(180):
    time.sleep(60)
PY
            nohup bash -c "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE; export PATH=\$HOME/.local/bin:\$PATH; for i in \$(seq 1 60); do [ -f '$STOP_FILE' ] && break; $COLAB exec -s $SESSION --timeout 0 -f '$STATE_DIR/keepalive_a100.py' >> '$STATE_DIR/a100_keepalive.log' 2>&1; sleep 10; done" >/dev/null 2>&1 &
            log "keepalive anchor started on $SESSION (pid $!)"
            exit 0
        else
            BRIEF=$(echo "$OUT" | tr '\n' ' ' | sed 's/  */ /g' | tail -c 260)
            log "attempt=$ATTEMPT $GPU failed (rc=$RC): $BRIEF"
        fi
    done

    for _ in $(seq 1 30); do
        [ -f "$STOP_FILE" ] && break 2
        [ -f "$READY_FILE" ] && break 2
        sleep 10
    done
done

log "a100_hunter exiting cleanly"
