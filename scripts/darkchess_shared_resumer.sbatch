#!/usr/bin/env bash
# CPU-only supervision. All GPU computation stays in the existing allocation.
#SBATCH --job-name=dc-shared-resumer
#SBATCH --partition=mit_preemptable
#SBATCH --account=mit_general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=512M
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --open-mode=append
#SBATCH --output=logs/shared-resumer-%j.out
set -euo pipefail
cd /orcd/home/002/jumeng/gravel-road/experiments/shared-training-league
resumer_pid=
stop_resumer() {
  [[ -z "$resumer_pid" ]] || kill -TERM -- "-$resumer_pid" 2>/dev/null || true
  [[ -z "$resumer_pid" ]] || wait "$resumer_pid" 2>/dev/null || true
}
requeue_resumer() {
  trap - USR1 TERM INT
  stop_resumer
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
}
trap requeue_resumer USR1
trap 'stop_resumer; exit 0' TERM INT
setsid /orcd/home/002/jumeng/gravel-road/.venv/bin/python -u \
  scripts/darkchess_shared_resumer.py "$@" &
resumer_pid=$!
wait "$resumer_pid"
