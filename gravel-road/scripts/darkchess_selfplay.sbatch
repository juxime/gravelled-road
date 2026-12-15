#!/usr/bin/env bash
#SBATCH --job-name=puffer-darkchess-selfplay
#SBATCH --account=gabrielefarina
#SBATCH --partition=voltagepark
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --signal=B:USR1@3600
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/darkchess-selfplay-%j.out
#SBATCH --error=logs/darkchess-selfplay-%j.err
set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the PufferLib workspace}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
requeue=${DARKCHESS_REQUEUE:-1}
max_seconds=${DARKCHESS_SWEEP_MAX_SECONDS:-18000}
[[ "$requeue" == 0 || "$requeue" == 1 ]] || { echo 'DARKCHESS_REQUEUE must be 0 or 1.' >&2; exit 2; }
[[ "$max_seconds" =~ ^[1-9][0-9]*$ ]] || { echo 'DARKCHESS_SWEEP_MAX_SECONDS must be positive.' >&2; exit 2; }
state=logs/darkchess_selfplay
mkdir -p "$state/darkchess" checkpoints/darkchess_selfplay
# The stable search directory belongs to one single-GPU job, across requeues.
exec 9>"$state/sweep.lock"
flock -n 9 || { echo 'This continuous sweep already has an owner.' >&2; exit 1; }
test ! -f "$state/STOP" || { echo 'STOP requested; leaving sweep stopped.'; exit 0; }
printf 'Starting job=%s step=%s restart=%s requeue=%s at=%s\n' "$SLURM_JOB_ID" "${SLURM_STEP_ID:-batch}" "${SLURM_RESTART_COUNT:-0}" "$requeue" "$(date -u +%FT%TZ)"
league_args_text=$(python3 scripts/prepare_darkchess_selfplay.py --print-args)
mapfile -t league_args <<< "$league_args_text"
[[ ${#league_args[@]} == 8 ]] || { echo 'Incomplete league configuration' >&2; exit 1; }
./build/test_darkchess_selfplay_cuda
# Verify the GPU-training-to-CPU-match handoff before starting the sweep.
./build/puffer_darkchess_selfplay train \
    --base.run_id="selfplay_smoke_${SLURM_JOB_ID}_${SLURM_STEP_ID:-batch}_${SLURM_RESTART_COUNT:-0}" \
    --base.log_dir=logs/selfplay_qualification \
    --base.checkpoint_dir=checkpoints/selfplay_qualification \
    --train.gpus=1 --train.total_timesteps=131072 \
    --vec.total_agents=128 --train.minibatch_size=1024 \
    --policy.hidden_size=64 --policy.num_layers=3 \
    "${league_args[@]}" --selfplay.eval_league_games=16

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

./build/puffer_darkchess_selfplay sweep \
    --train.gpus=1 --sweep.gpus=1 --sweep.max_runs=0 \
    --sweep.resume_dir="$state/darkchess" \
    --sweep.resume_metric=selfplay/league_score \
    --sweep.stop_file="$state/STOP" \
    --sweep.max_seconds="$max_seconds" \
    --base.log_dir="$state" \
    --base.checkpoint_dir=checkpoints/darkchess_selfplay "${league_args[@]}" &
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
