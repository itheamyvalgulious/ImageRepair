# 50s short-cell heartbeat: keeps the Colab kernel busy (liveness anchor) while
# printing live trainer status. Executed via `colab exec --timeout 90` in a loop.
# Prints, per line: heartbeat | trainer proc count | gpu util/mem | last train log line.
import subprocess
import time

for _ in range(9):
    try:
        n = subprocess.run(
            ["pgrep", "-fc", "python3 scripts/run_milestone2[.]py"], capture_output=True, text=True
        ).stdout.strip()
    except Exception:
        n = "?"
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
            capture_output=True, text=True,
        ).stdout.strip()
    except Exception:
        gpu = "n/a"
    try:
        tail = subprocess.run(
            ["tail", "-n", "1", "/content/work/train_branch.log"],
            capture_output=True, text=True, errors="replace",
        ).stdout.strip()[-260:]
    except Exception:
        tail = "(no log)"
    print(f"[hb] procs={n} gpu={gpu} | {tail}", flush=True)
    time.sleep(5)
