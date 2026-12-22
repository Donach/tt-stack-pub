# Agentic bring-up and operation guide

This guide is written for a coding agent (or a careful operator) with shell access to two prepared hosts: the **TT host** (2× P150a) and the **decode host** (4× RTX 3080). Follow it in order. Do not skip a gate because health returned 200.

## 0. Safety and invariants

1. **One config, one change at a time.** The configuration is in [`configs/`](../configs/). Do not invent new knobs from memory or older docs.
2. **Back up before edit.** Copy the affected side's env/args + launcher + worker code with a timestamp. Router, broker and decode are a matched set: restore them together.
3. **TT and decode are changed separately.** Keep TT healthy; set router to TT-only before stopping or changing decode. Keep decode healthy before stopping or changing TT.
4. **Never run the broker and decode out of order.** Start broker first, wait for its socket/arena, then decode consumers.
5. **Never copy prompt/token logs off-host.** The optional token log contains full token IDs (reconstructable text). Keep only aggregate stats.
6. **No device hang diagnosis by blind retry.** On `DeviceTimeoutError`, `0xffffffff`, or a wedged card: stop the container gracefully, reset the device with the vendor tool, wait at least 25 seconds, probe with a tiny tensor before relaunching heavy work.
7. **Do not report performance without the record.** Use the current boot's banners, exact flags, model checkpoint, batch, context, sampling, concurrency and repetition count.

## 1. Preconditions

Confirm on each host before starting:

```bash
# TT host
ls -l /dev/tenstorrent/0 /dev/tenstorrent/1
# 1 GiB hugepages: 2 per card (4 GiB total) is the measured production value
cat /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages
# host memory: production used 76 GiB container limit on a >=94 GiB host
free -g

# decode host
nvidia-smi -L                      # 4x RTX 3080 10 GB
free -g                            # >=188 GiB recommended (32 GiB CPU KV + 24 GiB broker + engine)
# fast link to TT host
ip link show
# model snapshot and runtime present under your ${PD_ROOT}
ls "${PD_ROOT}/hf"
```

Required reachability:

- TT host port `8000` reachable by the router on the decode host.
- Decode host port `18731` reachable by the TT host (the only TCP export target allowed by `QWEN36_PD_EXPORT_TARGET_ALLOW`).
- Router port `8790` reachable by clients/gateway; optional gateway in front.
- SSH/automation between hosts is operator-provided; nothing in this repo assumes a login.

## 2. Prepare the decode side (code and environment)

On NixOS, the `pd-decode` module does all of this section and section 4: see [`deploy.md`](deploy.md). The steps below are the manual path for a host without NixOS.

On the decode host, under `${PD_ROOT}`:

1. Install the vLLM 0.32 CPython 3.12/CUDA 13 environment from the production lock (`nix build .#vllm-env`, or `pip install --no-deps --require-hashes -r rtx/requirements.lock` in a new venv) and the model snapshot. Also install `xxhash` into the venv or point `PD_PYLIB` at a directory that provides it: the broker and connector import it through `pd/wire.py` (the Nix `pd-decode` module adds it automatically).
2. Copy this repo's runtime sources:
   - `pd/router.py`, `pd/policy.py`, `pd/adaptive.py`, `pd/costmodel.py`, `pd/kv_events.py`, `pd/tokenize_hf.py`, `pd/tracker.py`, `pd/ttbreaker.py`, `pd/ttgate.py`, `pd/token_log.py`, `pd/prompt_guard.py`, `pd/live_check.py` → `${PD_ROOT}/pd-split/router/`
   - `pd/wire.py`, `pd/sender.py`, `pd/receiver.py`, `pd/ring.py`, `pd/broker.py` → `${PD_ROOT}/pd-split/transport/`
   - `pd/tt_handoff_connector.py`, `pd/bfp_unpack.py`, `pd/layout.py`, `pd/sources.py`, `pd/state_import.py`, `pd/private_cpu_offload.py` → `${PD_ROOT}/pd-split/connector/`
   - the **worker guard copy**: place only `prompt_guard.py` in `${PD_ROOT}/pd-split/guard/` (do not put the whole `router/` dir on the decode worker `PYTHONPATH`; it shadows modules).
   - `rtx/rtxopt/` → `${PD_ROOT}/pd-split/rtxopt/`
3. Build generated overlays against the installed vLLM package:
   ```bash
   VLLM_DIR=<path-to-installed-vllm-package> bash "${PD_ROOT}/pd-split/rtxopt/build-overlay.sh"
   ```
   The script copies matching vLLM files and applies the two pinned diffs. It does not compile CUDA.
4. Build the native RTX helper extensions from the included sources with `nix build .#rtxopt` (it holds the overlays and the `.so` files; recipe in `nix/pkgs/rtxopt/native-source.nix`) and install them under `${PD_ROOT}/pd-split/rtxopt/`. Verify their output banners match [`configs/rtx-decode.env`](../configs/rtx-decode.env).
5. Set `DRAFT_VOCAB_FILE` to a draft vocabulary ranking (`.npy` with a `.json` sidecar). The public-corpus ranking is `nix build .#draft-vocab-public`. Do not ship someone else's traffic-derived ranking in a public install.
6. Expand [`configs/rtx-decode.env`](../configs/rtx-decode.env) and [`configs/kv-transfer-config.json`](../configs/kv-transfer-config.json) with your host values and target URLs. Check JSON validity:
   ```bash
   python3 -m json.tool configs/kv-transfer-config.json >/dev/null
   ```

## 3. Bring up the TT prefill host

On NixOS, the `tt-host` and `tt-prefill` modules do this section; with Tenstorrent's CLI, `tt serve` does it. See [`deploy.md`](deploy.md). The steps below are the manual path.

1. Pull `ghcr.io/donach/vllm-tt:k2-mr-pk3r-serve` on the TT host, or build it with [`tt-image/`](../tt-image/README.md). Check it with `tt-image/verify-image.py` or compare `docker image inspect` layer diff_ids with `tt-image/pins.json`.
2. Copy [`configs/tt-serving.env`](../configs/tt-serving.env) and [`configs/tt-serving.args.json`](../configs/tt-serving.args.json) to `${TT_ROOT}` and substitute placeholders.
3. Start the container with `--network host --shm-size 2g --cap-add CAP_SYS_NICE --stop-timeout 60 --memory 76g`, both `/dev/tenstorrent/0` and `/dev/tenstorrent/1`, `-v /dev/hugepages-1G:/dev/hugepages-1G`, the model and cache directories mounted at the same paths, and the server args from `tt-serving.args.json`. The kernel overlay and serving files are already in the image, so no source mounts are needed.
4. Wait for readiness and inspect the **current boot** log:
   ```bash
   curl -fsS "http://${TT_HOST}:8000/health"
   curl -fsS "http://${TT_HOST}:8000/v1/models"
   ```
   Require: served name `qwen3.8-27b-tt`, every banner in `nix/tt/expected-banners.json` (device/KV/host-tier self-test exact, `QWEN36_PD_EXPORT engaged: wire format v1`, `QWEN36_PD_VISUAL_EXPORT` when vision is enabled), and a real completion:
   ```bash
   curl -fsS "http://${TT_HOST}:8000/v1/chat/completions" \
     -H 'Content-Type: application/json' \
     -d '{"model":"qwen3.8-27b-tt","messages":[{"role":"user","content":"Say hello in 3 words."}],"temperature":0,"max_tokens":16}'
   ```
5. Do not start the router yet if the decode path is still being brought up; TT `:8000` is already usable as standalone fallback.

## 4. Bring up the broker, decode and router on the decode host

Start in this order; after each step check readiness before starting the next.

1. **Broker** — from [`configs/broker.env`](../configs/broker.env):
   ```bash
   source configs/broker.env
   export PYTHONPATH="${PD_PYLIB:+$PD_PYLIB:}${PD_ROOT}/pd-split/transport:${PYTHONPATH:-}"
   python3 -u "${PD_ROOT}/pd-split/transport/broker.py" \
     --bind 0.0.0.0 --port "${PD_BROKER_PORT:-18731}" \
     --arena-mb "${PD_ARENA_MB:-24576}" --ranks "${PD_RANKS:-4}" \
     --name "${PD_BROKER_NAME:-pd-handoff}" ${PD_BROKER_ARGS:-}
   ```
   Check the broker log for the arena size and listening socket; it must be up before decode.

2. **RTX decode** — use [`configs/rtx-decode.env`](../configs/rtx-decode.env) and [`configs/rtx-decode.args.json`](../configs/rtx-decode.args.json), with `PYTHONPATH` including `${PD_ROOT}/pd-split/connector`, `${PD_ROOT}/pd-split/transport`, `${PD_ROOT}/pd-split/guard`, and `${PD_ROOT}/pd-split/rtxopt`. Launch `vllm serve <model>` with the exact args (including `--kv-transfer-config "$(cat configs/kv-transfer-config.json)"`). Wait up to 30 min on a cold boot for FlashInfer/inductor/cudagraph caches; ~105 s warm.
   Require on every TP worker current-boot banners listed in `EXPECT_BANNERS`, `/health` 200, `/v1/models` listing `pdrtx`, and a real completion:
   ```bash
   curl -fsS "http://127.0.0.1:8765/v1/chat/completions" \
     -H 'Content-Type: application/json' \
     -d '{"model":"pdrtx","messages":[{"role":"user","content":"Say hello in 3 words."}],"temperature":0,"max_tokens":16}'
   ```

3. **Router** — use [`scripts/start-router.sh`](../scripts/start-router.sh) (it sources the env files and expands `configs/router.args.json`), or with your service template keep `PYTHONPATH` to the router directory only and pass `--tokenizer "${TOKENIZER_DIR}"` plus the placeholder-expanded `configs/router.args.json`:
   ```bash
   export PYTHONPATH="${PD_ROOT}/pd-split/router"
   python3 -u "${PD_ROOT}/pd-split/router/router.py" \
     --tokenizer "${TOKENIZER_DIR}" <expanded configs/router.args.json arguments>
   ```
   The router interpreter needs `httpx`, `starlette`, `uvicorn`, `jinja2`, `transformers`, and `pyzmq` + `msgspec` for `--kv-events-endpoint` (the Nix `pd-router-python` has all of them; without `pyzmq`/`msgspec` the router logs `PD_ROUTER kv-events disabled` and falls back to the tracker estimate).
   Wait for health and check:
   ```bash
   curl -fsS "http://${ROUTER_HOST}:8790/health"
   curl -fsS "http://${ROUTER_HOST}:8790/v1/models"
   curl -fsS "http://${ROUTER_HOST}:8790/router/stats"
   ```
   `/health` must report RTX ready. Also inspect `/router/stats` / active config to confirm the route policy you intended (a health role is not proof of `--tt-only` state).

4. **One routed completion** (this is the first end-to-end gate):
   ```bash
   curl -fsS "http://${ROUTER_HOST}:8790/v1/chat/completions" \
     -H 'Content-Type: application/json' \
     -d '{"model":"qwen3.8-27b-pd","messages":[{"role":"user","content":"hello"}],"temperature":0,"max_tokens":16}'
   ```
   Then inspect the router's JSONL log line for `route`, `prompt_tokens`, `tt_prefill_s`, `handoff_wait_s`, `rtx_first_token_s`, `ttft_s` and the connector's import log line.

## 5. Verification gates

Run everything in [`verification.md`](verification.md). At minimum:

1. Router health + TT health + RTX health + routed completion.
2. Check `--tokenizer` outputs match decode `/tokenize` on representative chat shapes (roles, system merge, tool calls) before trusting handoff.
3. Full handoff, delta prefix hit, forced cold request, eviction-triggered fill, failed-import recompute, MTP KV import, long prompt, prefix resume.
4. Greedy equivalence (small prompt set + long/chunked prompt) against a single-engine reference.
5. GSM8K paired against reference; retrieval at 16k/32k; agent session recall.
6. Measure the published benchmark shape if you are making a performance claim; record exact config and raw summary.

If any gate fails, do not route production traffic through it. Restore TT-only (`--tt-only` / direct TT) and diagnose.

## 6. Operating modes and rollback

- **P/D normal:** router serves `qwen3.8-27b-pd`; TT exports, RTX decodes.
- **TT-only rollback:** set router `--tt-only` (or direct gateway to TT `:8000`); verify health and a completion. Use before any decode/broker maintenance.
- **Back to P/D:** only after RTX `/health` ready, broker up and a decode completion succeeds; then restore router P/D env and verify a routed completion and the expected boot banners.
- **Decode rollback:** restore the exact saved `decode.env` **and** matched connector/rtxopt code from the same backup; restart decode while TT is healthy; verify health + completion.
- **Broker restart:** coordinate with decode; restart broker, then decode, then router; verify routed completion.
- **TT rollback:** restore previous TT image/arm and env; health + completion before re-enabling router handoff.

## 7. Failure signatures (quick triage)

| Symptom | First check |
| --- | --- |
| Router health says RTX not ready | RTX process/port 8765, worker banners, OOM/GPU memory, connector import config |
| Every request falls back to RTX local prefill | TT health/port, target allowlist, broker reachability `:18731`, TT export banner |
| Handoff waits forever | broker running on decode host, `--broker pd-handoff` abstract socket, arena full (`PD_ARENA_MB`), inspect `/router/stats` and broker log |
| Fill failures under delta | connector actual prefix hit, `fill_allow` exact URLs (scheme/host/port), TT `/pd/fill` route |
| TT device hang / `0xffffffff` | graceful container stop, reset device, wait ≥25 s, probe tiny tensor; do not retry heavy work immediately |
| RTX worker crash on boot | current boot banners, overlay build vs installed vLLM version, context/graph capture size 64, GPU memory 0.845, prompt guard module path |
| CuB/slow decode or one request stalls | check prompt-logprob requests are rejected by guard; check decode concurrency and whether a prefill is landing on RTX (should not in normal P/D) |

## 8. What to tell a human

When handing back, report: hosts used, exact commit/config, image digest, model/checkpoint revision, broker/router/decode state, gates passed (with record paths), measured numbers if any, known limitations, and the current route mode. Do not call it healthy if only `/health` returned 200.
