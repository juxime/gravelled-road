#!/usr/bin/env bash
#SBATCH --job-name=darkchess-eval
#SBATCH --account=gabrielefarina
#SBATCH --partition=voltagepark
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:05:00
#SBATCH --output=logs/darkchess-eval-%j.out
#SBATCH --error=logs/darkchess-eval-%j.err
set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?}"
model=${1:?Checkpoint path required}
hidden=${2:?Hidden size required}
layers=${3:?Layer count required}
games=${4:-10000}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=1

# A zero decoder is an independent uniform-legal-action control, using the
# same inference, color randomization, masking and episode loop as the leader.
control="logs/uniform-control-${SLURM_JOB_ID}.bin"
python3 - "$model" "$control" <<'PY'
import sys
from pathlib import Path
source, target = map(Path, sys.argv[1:])
with target.open('wb') as output:
    output.truncate(source.stat().st_size)
PY
common=(--headless --policy.hidden_size="$hidden" --policy.num_layers="$layers"
    --env.num_agents=1 --env.num_bots=1 --env.seed=20261013
    --env.entropy_min=0.001 --env.entropy_max=0.001
    --vec.total_agents=128 --vec.num_buffers=2 --vec.num_threads=4
    --vec.num_policies=1 --vec.hist_policy_percent=0 --selfplay.enabled=0
    --base.async=0 --base.eval_episodes="$games" --base.eval_agents=128)
./build/puffer_darkchess eval "$model" "${common[@]}" --env.bot_policy=1 \
    > "logs/darkchess-eval-${SLURM_JOB_ID}-leader-vs-uniform.log"
tail -n 1 "logs/darkchess-eval-${SLURM_JOB_ID}-leader-vs-uniform.log"
./build/puffer_darkchess eval "$model" "${common[@]}" --env.bot_policy=2 \
    > "logs/darkchess-eval-${SLURM_JOB_ID}-leader-vs-greedy.log"
tail -n 1 "logs/darkchess-eval-${SLURM_JOB_ID}-leader-vs-greedy.log"
./build/puffer_darkchess eval "$control" "${common[@]}" --env.bot_policy=1 \
    > "logs/darkchess-eval-${SLURM_JOB_ID}-uniform-vs-uniform.log"
tail -n 1 "logs/darkchess-eval-${SLURM_JOB_ID}-uniform-vs-uniform.log"
