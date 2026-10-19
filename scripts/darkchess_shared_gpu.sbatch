#!/usr/bin/env bash
# Reconstruction PPO and independent offline pretraining share one GPU.
#SBATCH --job-name=dc-recon-pretrain
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_general
#SBATCH --nodelist=node3511
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --time-min=00:30:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --open-mode=append
#SBATCH --output=logs/shared-gpu-%j.out
set -euo pipefail
cd /orcd/home/002/jumeng/gravel-road/experiments/shared-training-league
group_pid=
stop_group() {
  [[ -z "$group_pid" ]] || kill -TERM -- "-$group_pid" 2>/dev/null || true
  [[ -z "$group_pid" ]] || wait "$group_pid" 2>/dev/null || true
}
requeue_group() {
  trap - USR1 TERM INT
  stop_group
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
}
trap requeue_group USR1
trap 'stop_group; exit 0' TERM INT
setsid bash scripts/darkchess_shared_group.sh "${1:?Pass the shared state directory}" &
group_pid=$!
wait "$group_pid"
