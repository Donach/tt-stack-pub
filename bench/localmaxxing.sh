#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Run the third-party llm-inference-bench decode matrix ("localmaxxing" matrix) against an OpenAI-compatible server.
#
# llm-inference-bench (github.com/local-inference-lab/llm-inference-bench) has NO license file. We do not copy or
# ship it. This script downloads the pinned file from its public repository at run time, checks its sha256, and runs
# it. Read the upstream repository before you use it.
#
#   pinned: tag v0.7.7, commit c71ec1f2b34a4f1c8f702f1750ccd70da0e389e2, llm_decode_bench.py
#   sha256: 12ff23289c8d8d4741a261ae2fb95aa3bb9b83e85732d8665011a0d0617f1dbe
#
# Usage: localmaxxing.sh --url http://HOST:PORT --model NAME [--api-key-env VAR] [--temperature 0.6]
#                        [--out FILE] [-- extra llm_decode_bench.py arguments]
#
# Python packages needed without Nix: httpx rich psutil.
# With Nix, LLM_DECODE_BENCH_PY points at the file that Nix already fetched and checked.
set -euo pipefail

REV=c71ec1f2b34a4f1c8f702f1750ccd70da0e389e2
SHA=12ff23289c8d8d4741a261ae2fb95aa3bb9b83e85732d8665011a0d0617f1dbe
SRC="https://raw.githubusercontent.com/local-inference-lab/llm-inference-bench/${REV}/llm_decode_bench.py"
PY=${PYTHON:-python3}

url="" model="" key_env="" temp="0.6" out=""
while [ $# -gt 0 ]; do
  case "$1" in
    --url) url=$2; shift 2 ;;
    --model) model=$2; shift 2 ;;
    --api-key-env) key_env=$2; shift 2 ;;
    --temperature) temp=$2; shift 2 ;;
    --out) out=$2; shift 2 ;;
    --) shift; break ;;
    -h|--help) sed -n '3,19p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1 (put llm_decode_bench.py arguments after --)" >&2; exit 2 ;;
  esac
done
[ -n "$url" ] && [ -n "$model" ] || { echo "need --url and --model" >&2; exit 2; }
out=${out:-localmaxxing-$(date -u +%Y%m%dT%H%M%SZ).json}

script=${LLM_DECODE_BENCH_PY:-}
if [ -z "$script" ]; then
  cache=${XDG_CACHE_HOME:-$HOME/.cache}/tt-stack-pub-bench
  mkdir -p "$cache"
  script=$cache/llm_decode_bench-$REV.py
  if [ ! -f "$script" ]; then
    echo "downloading $SRC" >&2
    curl -fsSL "$SRC" -o "$script.part"
    mv "$script.part" "$script"
  fi
fi
echo "$SHA  $script" | sha256sum -c --quiet - || { echo "sha256 mismatch for $script" >&2; exit 1; }

case "$temp" in
  0|0.0) echo "warning: temperature 0 makes the bench's repetition guard void many cells (greedy loops)." \
              "We publish T=0.6." >&2 ;;
esac

key_args=()
if [ -n "$key_env" ]; then
  key=${!key_env:-}
  [ -n "$key" ] || { echo "environment variable $key_env is empty" >&2; exit 2; }
  key_args=(--api-key "$key")
fi

# Our matrix: decode concurrency 1,2,4,8,16 x context 0..128k, 30 s cells; prefill 4k..128k; no self-update.
export LLM_BENCH_NO_UPDATE_CHECK=1
exec "$PY" "$script" --host "$url" --model "$model" "${key_args[@]}" \
  --concurrency 1,2,4,8,16 --contexts 0,4k,16k,32k,64k,128k \
  --prefill-contexts 4k,8k,16k,32k,64k,128k \
  --duration 30 --temperature "$temp" --display-mode plain --no-hw-monitor \
  --output "$out" "$@"
