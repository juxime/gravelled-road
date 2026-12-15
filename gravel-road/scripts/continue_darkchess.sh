#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
test -x build/puffer_darkchess
test -x build/test_darkchess_cuda
mkdir -p logs/darkchess_continuous/darkchess
python3 - <<'PY'
import configparser
from pathlib import Path
import shutil

root = Path('logs/darkchess_continuous')
if (root / 'STOP').exists():
    raise SystemExit('Sweep STOP file exists; remove it only when intentionally restarting.')
source = Path('logs/job_59199/darkchess')
count = 0
for path in sorted(source.glob('sweep_*.ini')):
    config = configparser.ConfigParser(interpolation=None)
    config.read(path)
    if not config.has_option('metrics', 'selfplay/bot_ladder_perf'):
        continue
    target = root / 'darkchess' / path.name
    if target.exists():
        if target.read_bytes() != path.read_bytes():
            raise SystemExit(f'Conflicting seed observation: {target}')
    else:
        shutil.copyfile(path, target)
    count += 1
if not count:
    raise SystemExit('No completed trial history found; refusing to start a fresh search.')
print(f'Preserved {count} completed trial observations for continuation.', flush=True)
PY
# Caller can inspect this ID, use scancel to stop immediately, or touch
# logs/darkchess_continuous/STOP to finish the current trial and stop.
sbatch --parsable scripts/darkchess_continue.sbatch
