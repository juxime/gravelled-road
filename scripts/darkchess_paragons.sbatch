#!/usr/bin/env bash
#SBATCH --job-name=puffer-darkchess-paragons
#SBATCH --account=gabrielefarina
#SBATCH --partition=voltagepark
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --signal=B:USR1@3600
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/darkchess-paragons-%j.out
#SBATCH --error=logs/darkchess-paragons-%j.err
set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the PufferLib workspace}"
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
requeue=${DARKCHESS_REQUEUE:-1}
max_seconds=${DARKCHESS_SWEEP_MAX_SECONDS:-18000}
gpus=${DARKCHESS_SWEEP_GPUS:-${SLURM_GPUS_ON_NODE:-1}}
lock_wait=${DARKCHESS_LOCK_WAIT_SECONDS:-0}
[[ "$requeue" == 0 || "$requeue" == 1 ]] || { echo 'DARKCHESS_REQUEUE must be 0 or 1.' >&2; exit 2; }
[[ "$max_seconds" =~ ^[1-9][0-9]*$ ]] || { echo 'DARKCHESS_SWEEP_MAX_SECONDS must be positive.' >&2; exit 2; }
[[ "$gpus" =~ ^[1-9][0-9]*$ ]] || { echo 'DARKCHESS_SWEEP_GPUS must be positive.' >&2; exit 2; }
[[ "$lock_wait" =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'DARKCHESS_LOCK_WAIT_SECONDS must be nonnegative.' >&2; exit 2; }
if [[ -n "${SLURM_GPUS_ON_NODE:-}" ]] && (( gpus > SLURM_GPUS_ON_NODE )); then
    echo 'Requested sweep GPUs exceed the Slurm allocation.' >&2; exit 2
fi
if (( ${SLURM_CPUS_PER_TASK:-8} < 8 * gpus )); then
    echo 'Reserve at least eight CPUs per concurrent trial.' >&2; exit 2
fi
state=logs/darkchess_paragons
mkdir -p "$state" checkpoints/darkchess_paragons
test ! -f "$state/STOP" || { echo 'STOP requested; leaving sweep stopped.'; exit 0; }
printf 'Starting job=%s step=%s restart=%s requeue=%s gpus=%s at=%s\n' "$SLURM_JOB_ID" "${SLURM_STEP_ID:-batch}" "${SLURM_RESTART_COUNT:-0}" "$requeue" "$gpus" "$(date -u +%FT%TZ)"
# Qualification uses separate artifacts and can run before a migration releases
# the shared history. Only one coordinator may own the actual search directory.
/usr/bin/python3 scripts/qualify_darkchess_paragons.py --gpus="$gpus"
exec 9>"$state/sweep.lock"
echo "Qualification passed; waiting up to $lock_wait seconds for the sweep lock."
flock -w "$lock_wait" 9 || { echo 'This continuous sweep already has an owner.' >&2; exit 1; }
test ! -f "$state/STOP" || { echo 'STOP requested; leaving sweep stopped.'; exit 0; }

trainer_pid=
watchdog_pid=
draining=0
drain() {
    [[ "$draining" == 0 ]] || return 0
    draining=1
    echo 'Allocation ending; finishing the current trial.'
    if [[ -n "$trainer_pid" ]]; then kill -USR1 "$trainer_pid" 2>/dev/null || true; fi
    # An existing worker allocation belongs to its owner. A borrowed job step
    # must never requeue the whole allocation, including other worker activity.
    [[ "$requeue" == 1 ]] || return 0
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

/usr/bin/python3 scripts/darkchess_paragons.py run --max-seconds="$max_seconds" --gpus="$gpus" &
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
if [[ "$requeue" == 0 ]]; then
    echo 'Worker step complete; completed trials are saved for the continuation job.'
    exit 0
fi
printf 'Requeuing job=%s at=%s; completed trials will be replayed.\n' "$SLURM_JOB_ID" "$(date -u +%FT%TZ)"
scontrol requeue "$SLURM_JOB_ID"
