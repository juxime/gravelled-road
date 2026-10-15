#!/usr/bin/env bash
# One independent worker per GPU; all workers receive the same --state directory.
#SBATCH --job-name=darkchess-shared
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
#SBATCH --output=logs/darkchess-shared-%j.out
set -euo pipefail
cd -- "${SHARED_LEAGUE_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the shared-training-league worktree}}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
worker_pid=
stop_worker() {
    [[ -z "$worker_pid" ]] || kill -TERM -- "-$worker_pid" 2>/dev/null || true
    [[ -z "$worker_pid" ]] || wait "$worker_pid" 2>/dev/null || true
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
setsid /orcd/home/002/jumeng/gravel-road/.venv/bin/python -u scripts/darkchess_shared_league.py run "$@" &
worker_pid=$!
wait "$worker_pid"
