#!/usr/bin/env bash
# Train a fresh Darkchess policy against uniform legal random moves.
# Run inside a GPU allocation, after scripts/build_darkchess.sh cuda.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

run_id=${DARKCHESS_RUN_ID:-uniform_random_$(date -u +%Y%m%dT%H%M%SZ)}
steps=${DARKCHESS_STEPS:-100000000}
eval_games=${DARKCHESS_EVAL_GAMES:-1024}
[[ "$run_id" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Invalid run ID' >&2; exit 2; }
[[ "$steps" =~ ^[1-9][0-9]*$ ]] || { echo 'Steps must be positive' >&2; exit 2; }
[[ "$eval_games" =~ ^[1-9][0-9]*$ ]] || { echo 'Evaluation games must be positive' >&2; exit 2; }
test -x build/puffer_darkchess
state="logs/darkchess_random/$run_id"
mkdir -p "$state"
exec 9>"$state/train.lock"
flock -n 9 || { echo 'This training run already has an owner' >&2; exit 1; }
test ! -e "$state/started" || { echo 'Use a new run ID to preserve earlier artifacts' >&2; exit 1; }

command=(./build/puffer_darkchess train
    --base.run_id="$run_id"
    --base.log_dir=logs/darkchess_random
    --base.checkpoint_dir=checkpoints/darkchess_random
    --base.checkpoint_interval=12
    --base.eval_episodes="$eval_games"
    --base.eval_agents=128
    --base.load_model_path=None
    --env.num_agents=1 --env.num_bots=1 --env.bot_policy=1
    --env.max_plies=10000 --env.seed=73
    --selfplay.enabled=0 --teacher.enabled=0
    --vec.num_policies=1 --vec.hist_policy_percent=0
    --vec.total_agents=8192 --vec.num_buffers=2 --vec.num_threads=8
    --policy.hidden_size=512 --policy.num_layers=4
    --train.gpus=1 --train.total_timesteps="$steps"
    --train.horizon=64 --train.minibatch_size=32768
    --train.learning_rate=0.0003 --train.gamma=1 --train.gae_lambda=0.95
    --train.entropy_schedule=power_law --train.beta0=0.02 --train.beta_alpha=0.5)
printf '%q ' "${command[@]}" > "$state/command.txt"
printf '\n' >> "$state/command.txt"
printf 'run=%s host=%s job=%s step=%s started=%s\n' "$run_id" "$(hostname)" \
    "${SLURM_JOB_ID:-none}" "${SLURM_STEP_ID:-none}" "$(date -Is)" | tee "$state/started"
"${command[@]}"
date -Is > "$state/completed"
