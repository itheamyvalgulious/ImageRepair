#!/bin/bash
# Standalone heartbeat loop for one session (kernel-busy keepalive, no SSH usage).
set -u
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE
SESSION="$1"
PROJ_DIR="${PROJ_DIR:-$HOME/projects/ImageRepair}"
COLAB="${COLAB:-$PROJ_DIR/colab_wrap.sh}"
STATE_DIR="${STATE_DIR:-/tmp/imagerepair_colab}"
STOPFILE="$STATE_DIR/STOP_${SESSION}"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$STATE_DIR/branch_${SESSION}"
while [ ! -f "$STOPFILE" ]; do
    timeout 120 "$COLAB" exec -s "$SESSION" --timeout 90 -f "$PROJ_DIR/colab_ops/hb_train.py" >> "$STATE_DIR/branch_${SESSION}/hb.log" 2>&1
    sleep 10
done
