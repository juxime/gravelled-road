#!/usr/bin/env bash
set -euo pipefail
cd /orcd/home/002/jumeng/gravel-road/experiments/shared-training-league
shared_state=${1:?Pass the shared state directory}
dashboard_pid=
cleanup() {
  [[ -z "$dashboard_pid" ]] || kill "$dashboard_pid" 2>/dev/null || true
}
trap cleanup EXIT
/orcd/home/002/jumeng/gravel-road/.venv/bin/python scripts/darkchess_shared_dashboard.py \
  --state "$shared_state" --watch \
  --output /orcd/home/002/jumeng/.codex/visualizations/2026/10/14/01a13c53-d365-7762-b215-a46a36a5bac9/shared-training.html &
dashboard_pid=$!
/orcd/home/002/jumeng/gravel-road/.venv/bin/python scripts/darkchess_shared_league.py \
  run-group --state "$shared_state"
