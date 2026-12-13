#!/bin/bash
# VM-side trainer launcher. Lives on the VM so its own cmdline is short
# (`bash /content/work/colab/launch_train.sh ...`) and pgrep self-match is impossible.
# Usage: launch_train.sh "<args for run_milestone2.py>"
# Idempotent: flock prevents duplicate trainers; pgrep check avoids relaunching a live one.
set -u

WORKDIR=/content/work
CODE=$WORKDIR/code
LOG=$WORKDIR/train_branch.log
ARGS="${1:---device cuda --only-stage eval}"
ENVPREFIX="${2:-}"

LOCKFILE="$WORKDIR/launch_train.lock"
exec 9>"$LOCKFILE"
if ! flock -n 9; then
    echo "another launcher in progress, exiting"
    exit 0
fi

if pgrep -f "python3 scripts/run_milestone2[.]py" >/dev/null; then
    echo "ALREADY_RUNNING"
    exit 0
fi

if grep -aq "Finished stage\|Milestone 2 complete" "$LOG" 2>/dev/null; then
    echo "ALREADY_FINISHED"
    exit 0
fi

cd "$CODE" || exit 1
nohup env $ENVPREFIX python3 scripts/run_milestone2.py $ARGS > "$LOG" 2>&1 &
echo "LAUNCHED pid $!"
