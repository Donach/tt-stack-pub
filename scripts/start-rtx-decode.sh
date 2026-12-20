#!/usr/bin/env bash
# Start the RTX decode engine on the decode host.
# Required exported vars: PD_ROOT (the runtime root), MODEL_DIR, TT_HOST, DRAFT_VOCAB_FILE.
# DRAFT_VOCAB_FILE: a draft vocabulary ranking .npy with a .json sidecar of the same stem, for example
#   tt-image/patches/prod-local-metal/models/demos/blackhole/qwen36/tt/draft_vocab/thinkingcap-freq-rank.npy
# The broker must already be running and RTXOPT overlays/native extensions must be built.
set -euo pipefail

: "${PD_ROOT:?set PD_ROOT}"
: "${MODEL_DIR:?set MODEL_DIR to the decode checkpoint snapshot directory}"
: "${TT_HOST:?set TT_HOST}"
: "${DRAFT_VOCAB_FILE:?set DRAFT_VOCAB_FILE to a draft vocabulary ranking .npy}"
[ -f "${DRAFT_VOCAB_FILE%.npy}.json" ] || { echo "no ${DRAFT_VOCAB_FILE%.npy}.json sidecar" >&2; exit 1; }

HERE=$(cd "$(dirname "$0")/.." && pwd)
export RTX_PORT=${RTX_PORT:-8765}
export ROUTER_PORT=${ROUTER_PORT:-8790}

set -a
# shellcheck disable=SC1091
source "$HERE/configs/rtx-decode.env"
set +a

# Expand placeholders in env values too.
export RTXOPT_DRAFT_VOCAB_FILE=${RTXOPT_DRAFT_VOCAB_FILE/\$\{DRAFT_VOCAB_FILE\}/$DRAFT_VOCAB_FILE}
export RTXOPT_AR_Q8_SO=${RTXOPT_AR_Q8_SO/\$\{PD_ROOT\}/$PD_ROOT}

# Worker guard: prompt_guard.py must live alone in guard/ (not the whole router dir).
# The connector needs xxhash in the venv (pip install xxhash) or in PD_PYLIB.
# Same order as production: rtxopt first (its sitecustomize.py), then the guard, the connector and the transport.
export PYTHONPATH="${PD_ROOT}/pd-split/rtxopt:${PD_ROOT}/pd-split/guard:${PD_PYLIB:+$PD_PYLIB:}${PD_ROOT}/pd-split/connector:${PD_ROOT}/pd-split/transport:${PYTHONPATH:-}"
mkdir -p "${PD_ROOT}/results" "${PD_ROOT}/hf" "${PD_ROOT}/tmp" "${PD_ROOT}/vllmcache" "${PD_ROOT}/inductor" "${PD_ROOT}/triton" "${PD_ROOT}/fi"
export TMPDIR="${PD_ROOT}/tmp" HF_HOME="${PD_ROOT}/hf" VLLM_CACHE_ROOT="${PD_ROOT}/vllmcache"
export TORCHINDUCTOR_CACHE_DIR="${PD_ROOT}/inductor" TRITON_CACHE_DIR="${PD_ROOT}/triton" FLASHINFER_WORKSPACE_BASE="${PD_ROOT}/fi"
export HF_HUB_OFFLINE=1

# Expand the args array template.
mapfile -t ARGS < <(python3 - "$HERE/configs/rtx-decode.args.json" <<'PY'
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

KV_CFG=$(python3 - "$HERE/configs/kv-transfer-config.json" <<'PY'
import os, sys
s = open(sys.argv[1]).read()
for k, v in os.environ.items():
    s = s.replace("${%s}" % k, v)
print(s)
PY
)

exec vllm serve "$MODEL_DIR" "${ARGS[@]}" --kv-transfer-config "$KV_CFG"
