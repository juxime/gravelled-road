#!/usr/bin/env bash
#SBATCH --job-name=puffer-darkchess-paragons
#SBATCH --account=gabrielefarina
#SBATCH --partition=voltagepark
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:6
#SBATCH --cpus-per-task=48
#SBATCH --mem=144G
#SBATCH --time=1-00:00:00
#SBATCH --signal=B:USR1@2100
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/darkchess-paragons-%j.out
#SBATCH --error=logs/darkchess-paragons-%j.err
set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the PufferLib workspace}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
requeue=${DARKCHESS_REQUEUE:-1}
max_seconds=${DARKCHESS_SWEEP_MAX_SECONDS:-84300}
gpus=${DARKCHESS_SWEEP_GPUS:-${SLURM_GPUS_ON_NODE:-1}}
teacher=${DARKCHESS_TEACHER_MODE:-}
if [[ -z "$teacher" ]]; then
    if [[ "$gpus" =~ ^[1-9][0-9]*$ ]] && (( gpus >= 2 && gpus % 2 == 0 )); then teacher=paired; else teacher=hero; fi
fi
lock_wait=${DARKCHESS_LOCK_WAIT_SECONDS:-0}
[[ "$requeue" == 0 || "$requeue" == 1 ]] || { echo 'DARKCHESS_REQUEUE must be 0 or 1.' >&2; exit 2; }
[[ "$max_seconds" =~ ^[1-9][0-9]*$ ]] || { echo 'DARKCHESS_SWEEP_MAX_SECONDS must be positive.' >&2; exit 2; }
[[ "$gpus" =~ ^[1-9][0-9]*$ ]] || { echo 'DARKCHESS_SWEEP_GPUS must be positive.' >&2; exit 2; }
[[ "$lock_wait" =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'DARKCHESS_LOCK_WAIT_SECONDS must be nonnegative.' >&2; exit 2; }
[[ "$teacher" == hero || "$teacher" == none || "$teacher" == paired ]] || exit 2
if [[ "$teacher" == paired ]] && (( gpus < 2 || gpus % 2 )); then
    echo 'A paired search needs an even GPU count of at least two.' >&2; exit 2
fi
if [[ -n "${SLURM_GPUS_ON_NODE:-}" ]] && (( gpus > SLURM_GPUS_ON_NODE )); then
    echo 'Requested sweep GPUs exceed the Slurm allocation.' >&2; exit 2
fi
if (( ${SLURM_CPUS_PER_TASK:-8} < 8 * gpus )); then
    echo 'Reserve at least eight CPUs per concurrent trial.' >&2; exit 2
fi
state=logs/darkchess_paragons
mkdir -p "$state" checkpoints/darkchess_paragons
test ! -f "$state/STOP" || { echo 'STOP requested; leaving sweep stopped.'; exit 0; }
trainer_pid= qualification_pid= watchdog_pid= draining=0
drain_file="$state/drain-${SLURM_JOB_ID}-${SLURM_STEP_ID:-batch}-${SLURM_RESTART_COUNT:-0}-${BASHPID}"
drain() {
    [[ "$draining" == 0 ]] || return 0
    draining=1
    echo 'Allocation ending; finishing all active trials.'
    touch "$drain_file"
    [[ "$requeue" == 1 ]] || return 0
    ( sleep 1800; [[ -f "$state/STOP" ]] || scontrol requeue "$SLURM_JOB_ID" ) &
    watchdog_pid=$!
}
cancel() {
    trap - TERM INT
    [[ -z "$trainer_pid" ]] || kill -TERM "$trainer_pid" 2>/dev/null || true
    [[ -z "$qualification_pid" ]] || kill -TERM "$qualification_pid" 2>/dev/null || true
    [[ -z "$watchdog_pid" ]] || kill "$watchdog_pid" 2>/dev/null || true
    exit 143
}
wait_for() {
    local target=$1 result
    while true; do
        wait "$target"
        result=$?
        kill -0 "$target" 2>/dev/null || return "$result"
    done
}
finish() {
    [[ -z "$watchdog_pid" ]] || kill "$watchdog_pid" 2>/dev/null || true
    if [[ -f "$state/STOP" ]]; then
        echo 'STOP requested; completed active trials and stopped.'
    elif [[ "$requeue" == 0 ]]; then
        echo 'Worker step complete; allocation owner retains control.'
    else
        printf 'Requeuing job=%s at=%s; completed trials will be replayed.\n' "$SLURM_JOB_ID" "$(date -u +%FT%TZ)"
        scontrol requeue "$SLURM_JOB_ID"
    fi
    exit 0
}
trap drain USR1
trap cancel TERM INT
printf 'Starting job=%s step=%s restart=%s requeue=%s gpus=%s teacher=%s at=%s\n' "$SLURM_JOB_ID" "${SLURM_STEP_ID:-batch}" "${SLURM_RESTART_COUNT:-0}" "$requeue" "$gpus" "$teacher" "$(date -u +%FT%TZ)"
/usr/bin/python3 scripts/qualify_darkchess_paragons.py --gpus="$gpus" --teacher="$teacher" &
qualification_pid=$!
set +e
wait_for "$qualification_pid"
result=$?
set -e
qualification_pid=
[[ "$result" == 0 ]] || exit "$result"
[[ "$draining" == 0 ]] || finish
exec 9>"$state/sweep.lock"
echo "Qualification passed; waiting up to $lock_wait seconds for the sweep lock."
if ! flock -w "$lock_wait" 9; then
    [[ "$draining" == 0 ]] || finish
    echo 'This continuous sweep already has an owner.' >&2; exit 1
fi
test ! -f "$state/STOP" || finish
# Leave 35 minutes for full 500M-step trials, setup and evaluation.
# Holder steps can finish before their containing allocation does.
allocation_end=${DARKCHESS_ALLOCATION_END_EPOCH:-${SLURM_JOB_END_TIME:-}}
if [[ "$allocation_end" =~ ^[0-9]+$ ]]; then
    remaining=$(( allocation_end - $(date +%s) - 2100 ))
    (( remaining > 0 )) || finish
    (( max_seconds <= remaining )) || max_seconds=$remaining
fi
[[ "$draining" == 0 ]] || finish
/usr/bin/python3 scripts/darkchess_paragons.py run --max-seconds="$max_seconds" --gpus="$gpus" --teacher="$teacher" --drain-file="$drain_file" &
trainer_pid=$!
set +e
wait_for "$trainer_pid"
result=$?
set -e
[[ "$result" == 0 ]] || { echo "Sweep failed with exit $result; stopping." >&2; exit "$result"; }
finish
