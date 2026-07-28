#!/usr/bin/env bash
# poker44 miner launcher — fully .env-driven; nothing about identity is hardcoded.
# Reads wallet/hotkey/port/netuid from the repo-local .env and passes them to the
# bittensor neuron as CLI args (bittensor does not read these from the env). The
# model runtime keys (artifact, thresholds, model name/version) are loaded by the
# Python entrypoint's own .env loader, which skips blank values.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

# Load .env into this shell WITHOUT exporting (so blank keys never leak into the
# Python process env and poison the model manifest). Only used to build CLI args.
if [[ -f "$HERE/.env" ]]; then
  # shellcheck disable=SC1091
  set +u
  . "$HERE/.env"
  set -u
fi

PYBIN="${POKER44_PYTHON:-/root/venv/bin/python}"
NETUID="${POKER44_NETUID:-126}"
NETWORK="${POKER44_SUBTENSOR_NETWORK:-finney}"

missing=()
[[ -z "${POKER44_WALLET_NAME:-}" ]]   && missing+=(POKER44_WALLET_NAME)
[[ -z "${POKER44_WALLET_HOTKEY:-}" ]] && missing+=(POKER44_WALLET_HOTKEY)
[[ -z "${POKER44_AXON_PORT:-}" ]]     && missing+=(POKER44_AXON_PORT)
if (( ${#missing[@]} )); then
  echo "[start_miner] wallet identity not set in $HERE/.env: ${missing[*]}" >&2
  STANDBY="$(dirname "$HERE")/fleet_standby.py"
  if [[ -f "$STANDBY" ]]; then
    echo "[start_miner] entering STANDBY (loads model + verifies manifest, does NOT serve) until .env is set" >&2
    exec "$PYBIN" "$STANDBY" "$HERE"
  fi
  echo "[start_miner] (model + manifest load fine without them, but on-chain serving needs a registered wallet/hotkey and an axon port)" >&2
  exit 1
fi

exec "$PYBIN" model/poker44_miner.py \
  --netuid "$NETUID" \
  --wallet.name "$POKER44_WALLET_NAME" \
  --wallet.hotkey "$POKER44_WALLET_HOTKEY" \
  --subtensor.network "$NETWORK" \
  --axon.port "$POKER44_AXON_PORT" \
  --blacklist.force_validator_permit \
  --logging.info
