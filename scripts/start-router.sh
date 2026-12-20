#!/usr/bin/env bash
# Start the P/D router on the decode host.
# Required exported vars: PD_ROOT, TT_HOST, DECODE_HOST, RTX_PORT, ROUTER_PORT, ROUTER_HOST, TOKENIZER_DIR
set -euo pipefail

: "${PD_ROOT:?set PD_ROOT}"
: "${TT_HOST:?set TT_HOST}"
: "${DECODE_HOST:?set DECODE_HOST}"
: "${TOKENIZER_DIR:?set TOKENIZER_DIR}"

HERE=$(cd "$(dirname "$0")/.." && pwd)
export RTX_PORT=${RTX_PORT:-8765}
export ROUTER_PORT=${ROUTER_PORT:-8790}
export ROUTER_HOST=${ROUTER_HOST:-0.0.0.0}

set -a
# shellcheck disable=SC1091
source "$HERE/configs/broker.env"
# shellcheck disable=SC1091
source "$HERE/configs/router.env"
set +a

# The router directory only, as in production (no torch, no transport modules).
export PYTHONPATH="${PD_ROOT}/pd-split/router"
mkdir -p "${PD_ROOT}/results"

# Expand ${VAR} placeholders in the JSON args array using the current environment.
mapfile -t ARGS < <(python3 - "$HERE/configs/router.args.json" <<'PY'
import json, os, sys
args = json.load(open(sys.argv[1]))
def expand(x):
    if isinstance(x, str):
        for k, v in os.environ.items():
            x = x.replace("${%s}" % k, v)
        return x
    return x
for a in args:
    print(expand(a))
PY
)

exec python3 -u "${PD_ROOT}/pd-split/router/router.py" --tokenizer "$TOKENIZER_DIR" "${ARGS[@]}"
