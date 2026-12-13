# Runs via `colab exec` — THE kernel-busy anchor that keeps the runtime alive
# (Colab serves only ONE exec at a time; a busy kernel = live runtime).
# Idempotent: safe to run repeatedly; respawns LOOP_SH at most every 5 min,
# at most MAX_RESPAWNS times, then exits so a real failure isn't masked.
# Config via env: WORKDIR, LOOP_SH, LOG, TRAIN_PAT, MAX_RESPAWNS.
import subprocess, time, os

WORKDIR = os.environ.get("WORKDIR", "/content/work")
LOOP = os.environ.get("LOOP_SH", WORKDIR + "/colab/train_loop.sh")
LOG = os.environ.get("LOG", WORKDIR + "/train.log")
TRAIN_PAT = os.environ.get("TRAIN_PAT", "run_milestone")  # pgrep -f pattern for trainer
MAX_RESPAWNS = int(os.environ.get("MAX_RESPAWNS", "12"))
open(LOG, "a").close()

def alive(pat):
    return subprocess.run(["pgrep", "-f", pat], capture_output=True).returncode == 0

def last_log_line():
    try:
        t = subprocess.run(["tail", "-n", "5", LOG], capture_output=True, text=True, errors="replace").stdout.strip().splitlines()
        return t[-1] if t else "(log empty)"
    except Exception:
        return "(tail failed)"

def is_finished():
    try:
        with open(LOG, "r", errors="ignore") as f:
            return "train_loop finished" in f.read()
    except Exception:
        return False

respawns = 0
last_spawn = 0.0
while True:
    if is_finished():
        print("[wait] train_loop finished detected, exiting", flush=True)
        break
    trainer = alive(TRAIN_PAT)
    loop = alive("train_loop.sh")
    if not loop and not trainer:
        if respawns >= MAX_RESPAWNS:
            print(f"[wait] gave up after {respawns} respawns", flush=True)
            break
        if time.time() - last_spawn > 300:
            subprocess.Popen(["bash", LOOP], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True,
                             env=os.environ.copy())
            respawns += 1
            last_spawn = time.time()
            print(f"[wait] spawned train_loop (#{respawns})", flush=True)
    print(f"[wait] trainer={trainer} loop={loop} | {last_log_line()}", flush=True)
    time.sleep(120)
