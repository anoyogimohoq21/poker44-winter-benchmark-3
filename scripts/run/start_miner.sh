#!/bin/bash
# Start the Poker44 miner under pm2 using values from the project .env.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$HERE"
set -a; [ -f .env ] && . ./.env; set +a

PYBIN="${POKER44_PYTHON:-/root/venv/bin/python}"
NETUID="${POKER44_NETUID:-126}"
NETWORK="${POKER44_NETWORK:-finney}"
WALLET="${POKER44_WALLET_NAME:?set POKER44_WALLET_NAME in .env}"
HOTKEY="${POKER44_WALLET_HOTKEY:?set POKER44_WALLET_HOTKEY in .env}"
PORT="${POKER44_AXON_PORT:?set POKER44_AXON_PORT in .env}"
PM2_NAME="${POKER44_PM2_NAME:-poker44-miner}"

export PYTHONPATH="$HERE"
pm2 delete "$PM2_NAME" 2>/dev/null || true
pm2 start neurons/miner.py \
  --name "$PM2_NAME" \
  --interpreter "$PYBIN" \
  --cwd "$HERE" -- \
  --netuid "$NETUID" \
  --subtensor.network "$NETWORK" \
  --wallet.name "$WALLET" \
  --wallet.hotkey "$HOTKEY" \
  --axon.port "$PORT" \
  --blacklist.force_validator_permit \
  --logging.debug
echo "started miner pm2=$PM2_NAME wallet=$WALLET hotkey=$HOTKEY port=$PORT"
