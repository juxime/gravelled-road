#!/usr/bin/env bash
#SBATCH --job-name=puffer-darkchess
#SBATCH --account=gabrielefarina
#SBATCH --partition=voltagepark
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/darkchess-tune-%j.out
#SBATCH --error=logs/darkchess-tune-%j.err
set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the PufferLib workspace}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
# Keep Slurm's CUDA_VISIBLE_DEVICES: local GPU 0 is the allocated device.
test -x build/puffer_darkchess
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv
./build/test_darkchess_cuda

# Qualify real collection, PPO updates, checkpoint export, and bot evaluation
# inside the allocation before investing in the longer sweep.
./build/puffer_darkchess train \
    --base.run_id="smoke_${SLURM_JOB_ID}" --train.gpus=1 \
    --train.total_timesteps=131072 --base.checkpoint_interval=1 \
    --selfplay.eval_bot_games=64 --selfplay.eval_bot_envs=16 \
    --vec.total_agents=128 --train.minibatch_size=1024
smoke_checkpoint=$(ls "checkpoints/darkchess/smoke_${SLURM_JOB_ID}/"*.bin | sort | tail -n 1)
python3 scripts/submit_darkchess.py "$smoke_checkpoint" \
    --config "logs/darkchess/smoke_${SLURM_JOB_ID}.ini" \
    --output "submissions/smoke_${SLURM_JOB_ID}.zip"

exec ./build/puffer_darkchess sweep \
    --train.gpus=1 --sweep.gpus=1 \
    --sweep.max_runs="${DARKCHESS_TRIALS:-24}" \
    --base.checkpoint_dir="checkpoints/job_${SLURM_JOB_ID}" \
    --base.log_dir="logs/job_${SLURM_JOB_ID}" "$@"
