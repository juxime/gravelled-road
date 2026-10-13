#!/usr/bin/env bash
# Queue this as one task in an existing user-owned, otherwise idle GPU holder.
# Each exclusive six-GPU step runs for up to a day; only the holder owns requeue.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
task_root=$PWD
state=logs/darkchess_paragons
mkdir -p "$state"
export SLURM_SUBMIT_DIR="$task_root"
export DARKCHESS_REQUEUE=0 DARKCHESS_SWEEP_GPUS=6 DARKCHESS_TEACHER_MODE=paired
export DARKCHESS_LOCK_WAIT_SECONDS=60
step_pid=
cancel() {
    trap - TERM INT
    [[ -z "$step_pid" ]] || kill -TERM "$step_pid" 2>/dev/null || true
    [[ -z "$step_pid" ]] || wait "$step_pid" 2>/dev/null || true
    exit 143
}
trap cancel TERM INT
while [[ ! -f "$state/STOP" ]]; do
    allocation_end=$(/usr/bin/python3 - "$SLURM_JOB_ID" <<'PY'
from datetime import datetime, timezone
import re, subprocess, sys
job = subprocess.check_output(['scontrol', 'show', 'job', '-o', sys.argv[1]], text=True, timeout=20)
match = re.search(r'\bEndTime=(\S+)', job)
if not match or match[1] in ('Unknown', 'None'): raise SystemExit('Allocation end time is unavailable')
print(int(datetime.fromisoformat(match[1]).replace(tzinfo=timezone.utc).timestamp()))
PY
    )
    remaining=$(( allocation_end - $(date +%s) - 120 ))
    # Keep the holder task alive until its owner's warning when too little
    # time remains; that owner can requeue and resume this same task.
    if (( remaining <= 2400 )); then sleep 30; continue; fi
    window=$(( remaining < 86400 ? remaining : 86400 ))
    export DARKCHESS_ALLOCATION_END_EPOCH=$(( $(date +%s) + window ))
    export DARKCHESS_SWEEP_MAX_SECONDS=$(( window - 2100 ))
    duration=$(( (window + 59) / 60 ))
    srun --jobid="$SLURM_JOB_ID" --job-name=darkchess-paired \
        --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=48 \
        --gres=gpu:6 --mem=144G --time="$duration" --chdir="$task_root" \
        --open-mode=append --output="$task_root/logs/darkchess-paragons-${SLURM_JOB_ID}.out" \
        --error="$task_root/logs/darkchess-paragons-${SLURM_JOB_ID}.err" \
        /bin/bash scripts/darkchess_paragons.sbatch &
    step_pid=$!
    set +e
    wait "$step_pid"
    result=$?
    set -e
    step_pid=
    [[ "$result" == 0 ]] || exit "$result"
done
