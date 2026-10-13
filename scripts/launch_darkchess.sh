#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p logs
test -x build/puffer_darkchess || { echo 'Build first: scripts/build_darkchess.sh all' >&2; exit 1; }
# A socket failure or uncertain scheduler response must not be reported as a job.
timeout 30s sbatch --parsable scripts/darkchess_tune.sbatch "$@"
