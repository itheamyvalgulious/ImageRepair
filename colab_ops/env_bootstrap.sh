#!/bin/bash
# VM-side environment bootstrap for ImageRepair M2 retraining.
# Pushed to /content/work/env_bootstrap.sh and run under nohup on the Colab VM.
# Idempotent: safe to re-run on a freshly (re)built VM.
set -u
export PYTHONUNBUFFERED=1

WORKDIR=${WORKDIR:-/content/work}
CODE=${CODE:-$WORKDIR/code}
LOG=${LOG:-$WORKDIR/env_bootstrap.log}

echo "=== env_bootstrap started $(date) ===" >> "$LOG"

mkdir -p "$CODE" "$WORKDIR/colab" >> "$LOG" 2>&1
cd "$CODE" || { echo "=== ERROR: cannot cd to $CODE ===" >> "$LOG"; exit 1; }

# 1. Python dependencies
echo "=== pip install $(date) ===" >> "$LOG"
python3 -m pip install -q lpips diffusers datasets timm gdown einops accelerate scikit-image matplotlib scipy blobfile >> "$LOG" 2>&1
python3 -m pip install -q --no-deps facenet-pytorch >> "$LOG" 2>&1

# 2. guided-diffusion source
if [ ! -d "$CODE/guided_diffusion" ]; then
    echo "=== cloning guided-diffusion $(date) ===" >> "$LOG"
    rm -rf /tmp/guided-diffusion
    git clone --depth 1 https://github.com/openai/guided-diffusion.git /tmp/guided-diffusion >> "$LOG" 2>&1
    cp -r /tmp/guided-diffusion/guided_diffusion "$CODE/guided_diffusion" >> "$LOG" 2>&1
fi

# 3. Official celeba256_250000.pt (fast VM-side gdown preferred)
mkdir -p "$CODE/checkpoints"
if [ ! -f "$CODE/checkpoints/celeba256_250000.pt" ]; then
    echo "=== gdown celeba256_250000.pt $(date) ===" >> "$LOG"
    python3 -m gdown "1norNWWGYP3EZ_o05DmoW1ryKuKMmhlCX" -O "$CODE/checkpoints/celeba256_250000.pt" >> "$LOG" 2>&1
fi

# 4. Host SSH keypair (for VM-to-VM checkpoint push during eval phase)
mkdir -p /root/.ssh && chmod 700 /root/.ssh
if [ ! -f /root/.ssh/id_ed25519 ]; then
    ssh-keygen -t ed25519 -N '' -q -f /root/.ssh/id_ed25519
fi
cat /root/.ssh/id_ed25519.pub >> /root/.ssh/authorized_keys 2>/dev/null
chmod 600 /root/.ssh/authorized_keys 2>/dev/null
if ! grep -q '^Host vmpeer' /root/.ssh/config 2>/dev/null; then
    cat >> /root/.ssh/config <<'EOF'
Host vmpeer
    StrictHostKeyChecking no
    UserKnownHostsFile /dev/null
    User root
EOF
fi

# 5. Unit tests (uses facenet+LPIPS downloads on first run)
if [ ! -f "$CODE/checkpoints/bridge_flow_s2a.pt" ]; then
    echo "=== NOTE: bridge_flow_s2a.pt not yet uploaded (rsync in progress); unit tests run anyway ===" >> "$LOG"
fi
echo "=== running tests/test_all_modules.py $(date) ===" >> "$LOG"
if python3 tests/test_all_modules.py >> "$LOG" 2>&1; then
    echo "=== UNIT TESTS PASSED $(date) ===" >> "$LOG"
else
    echo "=== ERROR: unit tests failed $(date) ===" >> "$LOG"
fi

echo "=== ENV_READY $(date) ===" >> "$LOG"
