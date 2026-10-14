#!/usr/bin/env bash
# Submit from the repository root. All league state survives Slurm requeues.
#SBATCH --job-name=darkchess-checkpoint-league
#SBATCH --account=mit_general
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/darkchess-checkpoint-league-%j.out
set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH="/orcd/software/core/001/pkg/miniforge/26.7.2-0/bin:$PATH"
worker=
stop_worker() {
    [[ -z "$worker" ]] || kill -TERM -- "-$worker" 2>/dev/null || true
    [[ -z "$worker" ]] || wait "$worker" 2>/dev/null || true
}
requeue_job() {
    trap - USR1 TERM INT
    stop_worker
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
}
cancel() {
    trap - USR1 TERM INT
    stop_worker
    exit 0
}
trap requeue_job USR1
trap cancel TERM INT
setsid python3 -u scripts/darkchess_checkpoint_league.py run "$@" &
worker=$!
wait "$worker"
