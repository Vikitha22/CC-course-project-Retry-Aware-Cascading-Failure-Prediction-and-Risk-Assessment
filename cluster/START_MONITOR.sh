#!/usr/bin/env sh
# Live monitor for Online Boutique on kind. Run inside WSL. Extra arguments go to monitor.py, for example:
#   ./cluster/START_MONITOR.sh --window 30
#   ./cluster/START_MONITOR.sh --demo --window 5      (generated data, no cluster)
set -eu
cd "$(dirname "$0")/.."
exec python3 cluster/monitor.py "$@"
