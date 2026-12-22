# Operation and recovery

## Service order

Always start and stop in dependency order:

```text
start:    TT prefill -> broker -> RTX decode -> router -> gateway
stop:     gateway -> router -> RTX decode -> broker -> TT prefill
change:   TT and decode are never changed in the same window
```

The broker owns the shared-memory arena and abstract socket. Starting decode without it makes imports fail; restarting the broker under a running decode wedges the paired services.

## Health checks

```bash
TT=http://${TT_HOST}:8000
RTX=http://127.0.0.1:8765
ROUTER=http://${ROUTER_HOST}:8790

curl -fsS "$TT/health"
curl -fsS "$TT/v1/models"

curl -fsS "$RTX/health"
curl -fsS "$RTX/v1/models"

curl -fsS "$ROUTER/health"       # must report RTX ready
curl -fsS "$ROUTER/v1/models"
curl -fsS "$ROUTER/router/stats"
```

Then send a real completion through the router (see [`docs/verification.md`](verification.md)). A 200 from `/health` does not prove the model, connector, or route mode is correct.

## Route modes

The router keeps the public model name stable while the route changes:

- **P/D (normal):** TT prefills and exports; RTX decodes. Adaptive policy may keep a request on TT when RTX is saturated and TT has no prefill queued.
- **TT-only:** router `--tt-only` or direct gateway to TT `:8000`. Use as the first step of every decode/broker maintenance and as the failure rollback.
- **RTX-only:** direct decode control endpoint, for decode diagnostics. Standalone RTX concurrent decode with the mixed K8/V4 cache is not yet re-validated (see [`limitations.md`](limitations.md)).
- **Vision:** TT prefills media with visual N-1 export, RTX decodes; if that fails before the first byte and `--vision-tt-direct` is set, TT serves the request end to end.

Check the actual route in the router's JSONL log (`route`, `reason`, `adaptive.route`) and in `/router/stats`; do not assume the requested model alias tells you which engine decoded.

## Planned TT stop: drain hold

A TT stop or restart takes TT prefill away from the router. With the hold, no request is lost or cut off when you stop TT on purpose.

The NixOS module does this for you when `services.tt-stack-pub.tt-prefill.routerHold.url` is set (for example `http://<decode host>:8790`). The router must run with `--tt-breaker` and with `--tt-hold-allow <TT host IP>`. On `systemctl stop` or `restart` of the TT unit:

1. ExecStop sends `POST /router/tt-hold {"hold": true, "reason": "tt-prefill stop", "ttl_s": 1800}` to the router. The router opens its TT breaker: new requests go to RTX (prefill and decode), and no new request goes to TT.
2. ExecStop waits until TT has no running or waiting request (TT `/metrics`) and the router has no TT request in flight (`GET /router/tt-hold`). It waits at most `routerHold.drainSeconds` (default 120 s).
3. It stops the container with a 60 s grace. vLLM's `--shutdown-timeout 45` lets requests that are still running finish.
4. When the unit starts again and TT is ready, ExecStartPost sends `{"hold": false}`. The router's health probes close the breaker, and `--tt-drain` moves waiting work back to TT.

Every router call fails open: if the router is down or too old, the unit stops TT without a drain, as before. If the release fails, the hold ends at its TTL. `TimeoutStopSec` is `drainSeconds + 90` s.

To hold TT by hand (for example from the TT host before maintenance):

```bash
curl -fsS -X POST "$ROUTER/router/tt-hold" -H 'Content-Type: application/json' \
  -d '{"hold": true, "reason": "maintenance", "ttl_s": 1800}'
curl -fsS "$ROUTER/router/tt-hold"     # the hold and the TT requests still in flight
curl -fsS -X POST "$ROUTER/router/tt-hold" -H 'Content-Type: application/json' -d '{"hold": false}'
```

The POST works only from an address in `--tt-hold-allow` (403 from other addresses) and only with `--tt-breaker` (409 without it). The TTL is capped by `--tt-hold-max-s`.

## Rollback procedures

### Fast route rollback (no restart)

If the router exposes the TT-only mode switch/alias, switch the route to TT-only and verify:

```bash
# example: operator-approved mode switch; substitute your deployment's command
bash <router-control> mode tt-only
curl -fsS "$ROUTER/health"
curl -fsS "$ROUTER/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b-tt","messages":[{"role":"user","content":"hello"}],"temperature":0,"max_tokens":16}'
```

Return to P/D only after RTX health, broker readiness and a real decode completion succeed.

### Decode rollback

1. Put router in TT-only and verify TT health/completion.
2. Restore the saved decode env **and** the connector/rtxopt/sitecustomize files from the same timestamped backup. Configuration alone cannot revert code that changed the connector.
3. Restart decode. Wait for readiness (warm ~105 s, cold up to 30 min for cache builds).
4. Verify current-boot banners, `/health`, `/v1/models`, a decode completion.
5. Restore router P/D env and restart router; verify routed completion.

### Broker rollback/restart

Coordinate with decode. Stop decode, stop broker, restore broker env/code, start broker, start decode, start router; verify completion. Never restart the broker alone under live decode.

### TT rollback

Restore the previous TT image tag/id and arm env; restart the TT service (with the drain hold, the router moves traffic off TT first). Verify `/health`, models, current-boot banners and a completion. Only then restore router handoff. If TT is changed while decode is healthy, keep router TT-only until the new TT boot is verified.

## Failure recovery

### TT device hang or wedged card

Symptoms: `DeviceTimeoutError`, `MMIO per-op timeout`, `0xffffffff` on PCIe reads, a container that exits 137 on stop, or the card disappears from `tt-smi`.

1. Capture logs before removing/recreating the container.
2. Stop the TT container gracefully; wait for exit.
3. Reset the Tenstorrent device using the vendor tool (for example `tt-smi -r <n>`); wait at least 25 seconds.
4. Probe with a tiny tensor operation before relaunching the model.
5. If both cards wedged together, suspect software wedging the fabric; a host reboot may be required. Do not loop restarts.

### Broker arena full / handoff stall

- Check `PD_ARENA_MB` against largest concurrent handoffs and the configured TTL (`--ttl-held-s 1800`).
- Check the router log for TT export/queue and handoff wait; a single long export can hold the arena until consumed.
- Do not delete arena files or restart the broker alone; drain/stop decode consumers first.
- TT can log an export refusal while its own HTTP request still returns 200. The router treats the broker handoff as authoritative: it fails closed after 5 s if TT answered without starting an export, and waits for a complete, checksummed handoff otherwise. Check broker and connector logs, not only the TT status.

### Import failure

- Connector policy is `kv_load_failure_policy=recompute`; a failed import triggers local recompute, which is correct but slower.
- Inspect model/template identity, export allowlist match, frame checksums/completeness, actual prefix hit and fill authorization before changing memory knobs.
- For delta exports, a wrong prefix estimate must trigger a bounded fill or recompute, never reuse mismatched KV.

### RTX OOM or boot failure

- Check effective last-wins args: mixed cache `--kv-cache-dtype int4_per_token_head --attention-backend TRITON_ATTN`, `--gpu-memory-utilization 0.845`, graph capture size 64.
- Check host memory: 32 GiB CPU offload + 24 GiB arena coexist; container/system memory must cover both plus engine overhead.
- Check overlay build matches installed vLLM source version; missing hooks fail closed by design.
- Do not build native extensions on the card host; stage artifacts from a build machine.

### Slow or spiky decode

- Verify prompt-logprob requests are rejected by `prompt_guard`.
- In normal P/D, no prefill should land on RTX (except small fallbacks). Check router routes and RTX prefill counters; a route change that sends long prompts to RTX will slow every concurrent decoder.
- Check TT queue and router admission; long prompt prefill is serialized at `--tt-max-inflight 1`.

## Logs and privacy

- Router request log: one JSON line per request (`PD_ROUTER {json}`), including stage times and routes.
- Optional `--token-log` contains full prompt token IDs (reconstructable text). Keep it on the decode host, restrict permissions, and publish only aggregates.
- Broker/decode logs contain handoff IDs and import results; retain per-boot logs for diagnosis and scrub before sharing.

## Change discipline

1. Save paired backups of env, launcher, config JSON and worker code with a timestamp.
2. Change one side at a time.
3. Assert engagement banners on the current boot both before and after (a flag that silently fails closed looks like a null result).
4. Re-run gates in [`verification.md`](verification.md) on the exact combination before routing traffic.
5. Record the change, record path, config and rollback result; no record means the gate did not pass.
