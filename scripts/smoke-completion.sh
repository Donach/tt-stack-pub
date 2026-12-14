#!/usr/bin/env bash
# Send one real completion through a chosen endpoint.
# usage: smoke-completion.sh tt|rtx|router [model]
set -euo pipefail

target=${1:-router}
model=${2:-}
case "$target" in
  tt)
    url=${TT_URL:-http://${TT_HOST:?set TT_HOST}:8000}/v1/chat/completions
    model=${model:-qwen3.8-27b-tt}
    ;;
  rtx)
    url=${RTX_URL:-http://127.0.0.1:${RTX_PORT:-8765}}/v1/chat/completions
    model=${model:-pdrtx}
    ;;
  router)
    url=${ROUTER_URL:-http://${ROUTER_HOST:-127.0.0.1}:${ROUTER_PORT:-8790}}/v1/chat/completions
    model=${model:-qwen3.8-27b-pd}
    ;;
  *) echo "usage: $0 tt|rtx|router [model]" >&2; exit 2 ;;
esac

body=$(python3 - "$model" <<'PY'
import json, sys
print(json.dumps({
  "model": sys.argv[1],
  "messages": [{"role": "user", "content": "Say hello in three words."}],
  "temperature": 0,
  "max_tokens": 16
}))
PY
)

echo "POST $url model=$model" >&2
curl -fsS --max-time 120 "$url" -H 'Content-Type: application/json' -d "$body"
echo
