#!/usr/bin/env bash
# Start the P/D handoff broker on the decode host. Must be running before decode.
set -euo pipefail

: "${PD_ROOT:?set PD_ROOT to the decode runtime root containing pd-split/}"
HERE=$(cd "$(dirname "$0")/.." && pwd)
set -a
# shellcheck disable=SC1091
source "$HERE/configs/broker.env"
set +a

export PYTHONPATH="${PD_ROOT}/pd-split/pylib:${PD_ROOT}/pd-split/transport:${PYTHONPATH:-}"
mkdir -p "${PD_ROOT}/results"
exec python3 -u "${PD_ROOT}/pd-split/transport/broker.py" \
  --bind 0.0.0.0 \
  --port "${PD_BROKER_PORT:-18731}" \
  --arena-mb "${PD_ARENA_MB:-24576}" \
  --ranks "${PD_RANKS:-4}" \
  --name "${PD_BROKER_NAME:-pd-handoff}" \
  ${PD_BROKER_ARGS:-}
