#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
test -x build/puffer_darkchess_paragons_long
test -x build/evaluate_darkchess_gpu_long
test ! -f logs/darkchess_paragons/STOP || { echo 'Paragon STOP file exists.' >&2; exit 1; }
/usr/bin/python3 scripts/darkchess_paragons.py verify
active=$(squeue -h -u "$(id -un)" -n puffer-darkchess-paragons -o '%A')
if [[ -n "$active" ]]; then
    echo "A paragon continuation is already queued or running: $active" >&2
    exit 1
fi
sbatch --parsable "$@" scripts/darkchess_paragons.sbatch
