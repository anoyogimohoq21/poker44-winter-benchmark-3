#!/bin/bash
# Start the daily auto-retrain loop under pm2 (uses the public benchmark API).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$HERE"
set -a; [ -f .env ] && . ./.env; set +a
PYBIN="${POKER44_PYTHON:-/root/venv/bin/python}"
PM2_NAME="${POKER44_PM2_NAME:-poker44-miner}-retrain"
export PYTHONPATH="$HERE"
pm2 delete "$PM2_NAME" 2>/dev/null || true
pm2 start training/retrain_cinder.py \
  --name "$PM2_NAME" \
  --interpreter "$PYBIN" \
  --cwd "$HERE" -- \
  --loop --interval-hours 24
echo "started retrainer pm2=$PM2_NAME"
