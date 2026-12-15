#!/usr/bin/env bash
# One bounded refresh; cron schedules this at :00 and :30 on the hour.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec /usr/bin/timeout 300 /usr/bin/python3 scripts/constellation_darkchess.py --browser-refresh 1800 --all-arms
