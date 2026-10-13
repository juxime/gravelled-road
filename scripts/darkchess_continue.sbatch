#!/usr/bin/env bash
#SBATCH --job-name=puffer-darkchess-infinite
#SBATCH --account=gabrielefarina
#SBATCH --partition=voltagepark
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=7-00:00:00
#SBATCH --signal=B:USR1@3600
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/darkchess-continue-%j.out
#SBATCH --error=logs/darkchess-continue-%j.err
set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the PufferLib workspace}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
state=logs/darkchess_continuous
mkdir -p "$state/darkchess" checkpoints/darkchess_continuous
# The stable search directory belongs to one single-GPU job, across requeues.
exec 9>"$state/sweep.lock"
flock -n 9 || { echo 'This continuous sweep already has an owner.' >&2; exit 1; }
test ! -f "$state/STOP" || { echo 'STOP requested; leaving sweep stopped.'; exit 0; }
printf 'Starting job=%s restart=%s at=%s\n' "$SLURM_JOB_ID" "${SLURM_RESTART_COUNT:-0}" "$(date -u +%FT%TZ)"
./build/test_darkchess_cuda

trainer_pid=
watchdog_pid=
draining=0
drain() {
    [[ "$draining" == 0 ]] || return 0
    draining=1
    echo 'Allocation ending; finishing the current trial before requeue.'
    if [[ -n "$trainer_pid" ]]; then kill -USR1 "$trainer_pid" 2>/dev/null || true; fi
    # If a worker hangs, requeue before the hard wall time. Only that unfinished
    # trial is lost; completed INI observations are already durable.
    (
        sleep 3300
        if [[ ! -f "$state/STOP" ]]; then scontrol requeue "$SLURM_JOB_ID"; fi
    ) &
    watchdog_pid=$!
}
cancel() {
    trap - TERM INT
    [[ -z "$trainer_pid" ]] || kill -TERM "$trainer_pid" 2>/dev/null || true
    [[ -z "$watchdog_pid" ]] || kill "$watchdog_pid" 2>/dev/null || true
    exit 143
}
trap drain USR1
trap cancel TERM INT

./build/puffer_darkchess sweep \
    --train.gpus=1 --sweep.gpus=1 --sweep.max_runs=0 \
    --sweep.resume_dir="$state/darkchess" \
    --sweep.resume_metric=selfplay/bot_ladder_perf \
    --sweep.stop_file="$state/STOP" \
    --sweep.max_seconds=601200 \
    --base.log_dir="$state" \
    --base.checkpoint_dir=checkpoints/darkchess_continuous &
trainer_pid=$!
[[ "$draining" == 0 ]] || kill -USR1 "$trainer_pid" 2>/dev/null || true

# A trapped Slurm warning interrupts bash wait. Keep waiting until the actual
# trainer exits, so a warning cannot masquerade as a failed training process.
set +e
while true; do
    wait "$trainer_pid"
    result=$?
    kill -0 "$trainer_pid" 2>/dev/null || break
done
set -e
[[ -z "$watchdog_pid" ]] || kill "$watchdog_pid" 2>/dev/null || true
if [[ "$result" != 0 ]]; then
    echo "Sweep failed with exit $result; stopping instead of requeuing failures." >&2
    exit "$result"
fi
if [[ -f "$state/STOP" ]]; then
    echo 'STOP requested; completed the current trial and stopped.'
    exit 0
fi
printf 'Requeuing job=%s at=%s; completed trials will be replayed.\n' "$SLURM_JOB_ID" "$(date -u +%FT%TZ)"
scontrol requeue "$SLURM_JOB_ID"
