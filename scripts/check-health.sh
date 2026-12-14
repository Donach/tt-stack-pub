#!/usr/bin/env bash
# Check all three services. A 200 here is necessary, not sufficient: also run smoke-completion.sh.
set -euo pipefail

TT_URL=${TT_URL:-http://${TT_HOST:?set TT_HOST}:8000}
RTX_URL=${RTX_URL:-http://127.0.0.1:${RTX_PORT:-8765}}
ROUTER_URL=${ROUTER_URL:-http://${ROUTER_HOST:-127.0.0.1}:${ROUTER_PORT:-8790}}

check() {
  local name=$1 url=$2
  if curl -fsS --max-time 10 "$url" >/tmp/tt-stack-health.$$ 2>/dev/null; then
    echo "OK   $name  $url"
  else
    echo "FAIL $name  $url"; rm -f /tmp/tt-stack-health.$$; return 1
  fi
  if [ "$name" = "router-health" ]; then
    cat /tmp/tt-stack-health.$$
    echo
  fi
  rm -f /tmp/tt-stack-health.$$
}

rc=0
check tt-health "$TT_URL/health" || rc=1
check tt-models "$TT_URL/v1/models" || rc=1
check rtx-health "$RTX_URL/health" || rc=1
check rtx-models "$RTX_URL/v1/models" || rc=1
check router-health "$ROUTER_URL/health" || rc=1
check router-models "$ROUTER_URL/v1/models" || rc=1
check router-stats "$ROUTER_URL/router/stats" || rc=1
exit $rc
