#!/bin/bash
# Runs ON the Colab VM under nohup. OS-level: survives Jupyter kernel restarts.
set -u

WORKDIR=${WORKDIR:-/content/work}
CODE=${CODE:-$WORKDIR/code}
OUT=${OUT:-$WORKDIR/out}
LOG=${LOG:-$WORKDIR/train.log}
export PYTHONUNBUFFERED=1

mkdir -p "$OUT" "$CODE"
cd "$CODE" || { echo "=== ERROR: cannot cd to $CODE $(date) ===" >> "$LOG"; exit 1; }

# Prevent concurrent duplicate train_loop.sh executions
LOCKFILE="$WORKDIR/train_loop.lock"
exec 9>"$LOCKFILE"
if ! flock -n 9; then
    echo "=== train_loop already running, exiting $(date) ===" >> "$LOG"
    exit 0
fi

# Restore any previously synced artifacts from $OUT into $CODE (for preemption recovery)
for d in results figures checkpoints data/latents; do
    if [ -d "$OUT/$d" ]; then
        mkdir -p "$CODE/$d"
        cp -rn "$OUT/$d"/. "$CODE/$d"/ 2>/dev/null || true
    fi
done

# Periodic sync from $CODE artifacts to $OUT every 180s so supervisor can pull mid-milestone
sync_out() {
    for d in results figures checkpoints data/latents; do
        if [ -d "$CODE/$d" ]; then
            mkdir -p "$OUT/$d"
            cp -ru "$CODE/$d"/. "$OUT/$d"/ 2>/dev/null || true
        fi
    done
    local pack_dirs=""
    for d in results figures; do
        [ -d "$OUT/$d" ] && pack_dirs="$pack_dirs $d"
    done
    if [ -n "$pack_dirs" ]; then
        tar -czf "$WORKDIR/out_sync.tar.gz.tmp" -C "$OUT" $pack_dirs 2>/dev/null && mv "$WORKDIR/out_sync.tar.gz.tmp" "$WORKDIR/out_sync.tar.gz" 2>/dev/null || true
    fi
}

( exec 9>&-; while :; do sleep 180; sync_out; done ) &
SYNC_PID=$!
trap 'pkill -P $SYNC_PID 2>/dev/null || true; kill $SYNC_PID 2>/dev/null || true' EXIT

echo "=== train_loop started $(date) ===" >> "$LOG"
nvidia-smi >> "$LOG" 2>&1 || true

# Install dependencies if missing
if ! python3 -c "import lpips, facenet_pytorch, diffusers, datasets, timm, gdown, einops, accelerate, skimage, guided_diffusion.script_util" 2>/dev/null; then
    echo "=== Installing Python dependencies $(date) ===" >> "$LOG"
    python3 -m pip install -q lpips diffusers datasets timm gdown einops accelerate scikit-image matplotlib scipy blobfile >> "$LOG" 2>&1 || true
    python3 -m pip install -q --no-deps facenet-pytorch >> "$LOG" 2>&1 || true
    if [ ! -d "$CODE/guided_diffusion" ]; then
        rm -rf /tmp/guided-diffusion
        git clone --depth 1 https://github.com/openai/guided-diffusion.git /tmp/guided-diffusion >> "$LOG" 2>&1 || true
        cp -r /tmp/guided-diffusion/guided_diffusion "$CODE/guided_diffusion" >> "$LOG" 2>&1 || true
    fi
fi

# Quick unit verification
if ! python3 -c "import guided_diffusion.script_util; print('guided_diffusion OK')" >> "$LOG" 2>&1; then
    echo "=== ERROR: guided_diffusion import failed $(date) ===" >> "$LOG"
    exit 1
fi

echo "=== Running test_all_modules.py $(date) ===" >> "$LOG"
if ! python3 tests/test_all_modules.py >> "$LOG" 2>&1; then
    echo "=== ERROR: test_all_modules.py failed $(date) ===" >> "$LOG"
    exit 1
fi

run_step() {
    local name="$1"
    shift
    echo "=== Starting $name $(date) ===" >> "$LOG"
    "$@" >> "$LOG" 2>&1
    local rc=$?
    echo "=== Finished $name rc=$rc $(date) ===" >> "$LOG"
    sync_out
    if [ "$rc" -ne 0 ]; then
        echo "=== ERROR: $name failed with rc=$rc $(date) ===" >> "$LOG"
        exit "$rc"
    fi
}

# Milestone 1: Zero-Shot Benchmarks
if [ ! -f "$CODE/results/milestone1_zero_shot.json" ]; then
    run_step "Milestone 1" python3 scripts/run_milestone1.py --device cuda --num-eval 50
else
    echo "=== Skipping Milestone 1 (already exists) $(date) ===" >> "$LOG"
fi

# Milestone 2: Bridge Flow + 3-Paradigm Comparison
if [ ! -f "$CODE/results/milestone2_flow_3paradigms.json" ]; then
    run_step "Milestone 2" python3 scripts/run_milestone2.py --device cuda --epochs 15 --grpo-iters 300 --gan-iters 1000
else
    echo "=== Skipping Milestone 2 (already exists) $(date) ===" >> "$LOG"
fi

# Milestone 3: Latent Mini-MAR + 3-Paradigm Comparison
if [ ! -f "$CODE/results/milestone3_mar_3paradigms.json" ]; then
    run_step "Milestone 3" python3 scripts/run_milestone3.py --device cuda --epochs 150 --grpo-iters 250 --gan-iters 600
else
    echo "=== Skipping Milestone 3 (already exists) $(date) ===" >> "$LOG"
fi

# Milestone 4: Aggregated Report
run_step "Milestone 4" python3 scripts/run_milestone4_report.py

sync_out
echo "=== train_loop finished $(date) ===" >> "$LOG"
