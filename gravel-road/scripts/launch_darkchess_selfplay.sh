#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
test -x build/puffer_darkchess_selfplay
test -x build/evaluate_darkchess_league
test ! -f logs/darkchess_selfplay/STOP || { echo 'Self-play STOP file exists.' >&2; exit 1; }
python3 scripts/prepare_darkchess_selfplay.py --verify
active=$(squeue -h -u "$(id -un)" -n puffer-darkchess-selfplay -o '%A')
if [[ -n "$active" ]]; then
    echo "A self-play sweep is already queued or running: $active" >&2
    exit 1
fi
sbatch --parsable scripts/darkchess_selfplay.sbatch
