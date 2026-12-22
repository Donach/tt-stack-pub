# Limitations and known issues

These are real constraints of the published configuration. They are part of the configuration's contract, not footnotes to hide.

## Model and checkpoint

- **Hybrid architecture:** Qwen3.8-27B has 64 layers: 48 Gated DeltaNet (recurrent) + 16 full attention, plus an MTP draft head. State handoff must carry attention KV, GDN recurrent/convolution state and MTP KV. Matching tensor dimensions alone does not prove state compatibility.
- **Measured checkpoint:** the published numbers were measured on `wasifb/ThinkingCap-Qwen3.8-27B-AutoRound-W4A16` @ `cbbc1a94ae04ac0d4b1a6af0883e33f8c12eb8e4` (RTX W4A16 int4) and `donach/ThinkingCap-Qwen3.8-27B-bfp4-GPTQ-tt` @ `53cb5fef0789a3cf0452553ecab080d76d25df36` (TT bfp4 GPTQ G2). The public vanilla bundle `donach/qwen3.8-27b-p150x2` is a separate release; do not mix its weights with the measured RTX checkpoint and expect identical KV/state or performance.
- **MTP:** speculative decode uses the model's MTP head. Draft acceptance depends on the checkpoint and draft vocabulary ranking; the TT ranking (built from public corpora) ships in the image, see [`tt-image/README.md`](../tt-image/README.md); production's RTX ranking is traffic-derived and is not shipped. The public stack uses the public-corpus ranking on the RTX side too, so RTX draft acceptance, and the decode speed, can be lower than the published numbers. Build a ranking for your own traffic with the same builder.
- **License:** the repo holds no model weights. Both checkpoints are ThinkingCap derivatives under PolyForm Small Business 1.0.0 (Qwen base: Apache-2.0); the TT checkpoint is gated on Hugging Face. Read the terms before use.

## Hardware and host

- **P150a PCIe:** TT host PCIe can be Gen2 ×16 with BIOS lane limits. This is acceptable for prefill/export but raises host dispatch latency if TT is used for decode. The decode host needs adequate PCIe lanes/bandwidth for TP=4 collectives.
- **RTX 3080 P2P:** the stock GeForce driver has no peer-to-peer over PCIe. Production runs a patched open NVIDIA driver (615.71.09) that enables it, with a 16 GiB BAR1 per card ([`nix/modules/gpu-p2p.nix`](../nix/modules/gpu-p2p.nix)). This driver is experimental: its upstream warns that it can hang the machine or corrupt memory. Without it the published decode numbers do not apply. A GPU losing large-BAR/ReBAR can break the FlashInfer IPC path at warmup; check GPU BAR state.
- **Link bandwidth:** the handoff relies on a fast direct link. The measured configuration uses a 40 GbE point-to-point link (~2.8 GB/s application-level). A 10 GbE link is the minimum this workload tolerates; 1 GbE is too slow for the cold handoff volume.
- **Host RAM is part of the budget:** TT needs a 52 GiB host KV tier plus ~13 GiB prefix cache plus engine (container limit 76 GiB). Decode needs 32 GiB CPU KV offload + 24 GiB broker arena + decode engine. Do not size either host from GPU/device memory alone.

## Serving behavior

- **P/D does not eliminate queueing.** TT admits one prefill at a time (`--tt-max-inflight 1`, shortest-job-first). Long agent prompts queue; in the published mixed-load run first-word p95 including client queue was 75 s while decode stayed ~175 tok/s/user. This is a prefill-capacity/queueing limit, not a decode limit.
- **Adaptive routing changes the route.** A request may decode on TT when RTX is saturated and TT has no queued prefill. Read the router log's `route`/`adaptive.route`; do not assume `qwen3.8-27b-pd` always decoded on RTX.
- **TT-only is a fallback, not equivalent performance.** Under the same mixed load, TT-only delivered ~16 tok/s/user with 13 timeouts and 0.5% owner SLO. It exists for rollback and correctness, not steady-state throughput.
- **Vision split:** media prefill is TT, decode is RTX, with TT-direct fallback. The split is limited by the TT prefill queue and media placeholder checks; it is not a general vision benchmark.
- **Leave `QWEN36_SDPA_BLOCK_SPARSE` unset.** The model code has a block-sparse attention option for long prefill. It is faster, but in our retrieval gate it lost early needles past 128k tokens, so the published configuration does not use it.
- **A planned TT stop drains only with the router hold.** Without `routerHold.url` on the TT host and `--tt-hold-allow` on the router, stopping TT cuts off its running requests and the router finds out from failed probes. See [`operation.md`](operation.md#planned-tt-stop-drain-hold).
- **Prompt logprobs are rejected** by the decode guard. Do not enable the bypass: the request path has OOM-killed the engine.
- **Tokenizer/template identity matters.** The router applies the decode checkpoint's chat template and normalizes roles the way vLLM does; mismatched templates change token IDs and can corrupt prefixes/handoff.
- **The KV-events port leaks prompt tokens if it is reachable.** `--kv-events-config` binds `tcp://*:5557` on every interface, and vLLM puts the token IDs of each cached block in its events. The router subscribes on `127.0.0.1`. Nothing else may reach port 5557: the NixOS modules do not open it; with the scripts path, block it yourself. (`ipc://` also binds and was exercised with the real vLLM publisher, but it is not the published setting and has not been run through the systemd units.)
- **The handoff link is trusted point-to-point.** The wire has per-frame XXH64 integrity checks and an exact target allowlist, but no authentication, encryption or TLS. Keep the broker port on the private link (the Nix module opens it to the TT host only); do not expose it to an untrusted network.

## Open correctness/performance items

- **Standalone RTX-only concurrency with the mixed K8/V4 cache is not yet fully re-validated.** The P/D router path gates pass, but standalone RTX B8/32k decode showed a large regression in earlier testing (18.7 vs 65.3 tok/s/user). That comparison was thermally confounded: the GPU0 fan controller was stopped. With cooling restored, the remaining standalone losses were smaller in one cooled window (about −10.5% B4/32k, −7.2% B8/32k and −4.0% agentic B1, with +1.2–2.2% elsewhere), and those smaller losses are still open. Until re-validated, do not claim RTX-only mixed-cache performance from P/D numbers.
- **The KV-events prefix index has been checked against the real vLLM 0.32 wire format only on a CPU-only publisher.** The router's index, its eviction and clear handling and the dict encoding of `BlockStored`/`BlockRemoved`/`AllBlocksCleared` were run against vLLM 0.32.0's own `ZmqEventPublisher` and event structs (2026-12-22, no GPU involved). A live event stream from the real hybrid (Gated DeltaNet + attention) engine, its block groups, CPU-tier events (`medium`) and the effect on fills have not been captured yet. Until then the router's delta prefix can still disagree with the engine; the connector's hit check and fill remain the backstop.
- **The 5 s export-start grace is a fixed constant.** After TT answers, the router drops the handoff if the broker has not seen its first frame within 5 s (`pd/router.py`). Exports queue on TT (`QWEN36_PD_EXPORT_MAX_QUEUED_MB=12288`); at the measured ~2.8 GB/s a full queue is about 4.4 s of transfer (arithmetic from the published numbers, not measured). A slow start under a full queue would be reported as an export failure and the request recomputes locally. Not yet measured under mixed load.
- **Delta export assumes the router's estimate of the decode GPU prefix.** The connector verifies actual hits and requests fills/recomputes on mismatch; a mis-estimate costs a TT round trip or recompute, not wrong KV, but it can add latency.
- **Failures do not always fail the TT HTTP completion.** TT can log a refused export while its own HTTP request still returns 200. The router verifies the broker handoff and now fails closed after 5 s if TT answered without starting an export (and still waits for a complete, checksummed handoff); check the broker/connector result, not only the TT status.
- **No TT+TT configuration yet.** This repository publishes TT+NV. Building a Tenstorrent decode target and validating TT+TT is future work; do not describe it as part of the currently proven stack.

## Evidence scope

- The mixed-load numbers come from a single 15-minute window with production traffic overlapping; they are not a capacity guarantee across arbitrary workloads. They, the decode records and the 2026-12-14 prefill record were measured with the previous TT arm `ship-cdr8g-vision-pd`. The current arm changes only TT prefill kernels and was measured with the B=1 cold-prefill sweep and the quality gates (2026-12-21), not under mixed load.
- The 2026-12-21 prefill comparison has n=1 for the current arm, and the previous arm ran one day earlier on card firmware older than 19.17.2. The deltas include that firmware change.
- Cold prefill measurements have small clean-shot counts for some sizes (n=1–3); treat tails as directional.
- Results are tied to the named checkpoint, image, flags, host and sampling. Changing any of those requires a new gate and a new record.

## Reproduction gaps to know about

- **No full install on new hardware yet.** The NixOS modules pass VM tests without cards or GPUs, the TT image rebuild matches the production layers, and the native RTX kernels have the same machine code as production. A first install on new hardware is still the real test. See [`deploy.md`](deploy.md#8-what-was-tested-and-what-was-not).
- **`tt serve` path** (Tenstorrent CLI) runs without `--memory`, `--shm-size`, `CAP_SYS_NICE` and host networking, because the CLI has no options for them. Its speed is not measured.
- **Card firmware** (bundle 19.17.2 in production) is installed by hand with `tt-flash`; it is not declared in Nix.
- **The GHCR image can lag this repository.** The published configuration needs the 143 serving files in `tt-image/serve/files.json`, and a future arm change needs a new image push. Checked 2026-12-22 against the registry: `ghcr.io/donach/vllm-tt:k2-mr-pk3r-serve` (manifest `sha256:ad0fb046…`) has config `sha256:0998eb58…` and the 22 layer diff IDs of [`tt-image/pins.json`](../tt-image/pins.json), so it is the `-pfd` image, not the previous arm. The tag also exists as `k2-mr-pk3r-serve-<commit>` (`-b43370ad1461` is the same manifest). The tag `k2-mr-pk3r` (without `-serve`) is not published: it is the private production tag. Re-check a pulled image with `docker image inspect` against `pins.json` (or `verify-image.py` on a build); `tt-prefill-image.service` refuses a mismatch.
- **The `tt serve` bundle** ([`tt-bundle/release.json`](../tt-bundle/release.json)) builds on the current arm image `ship-cdr8g-vision-pd-pfd`. It is built and checked without cards; a first install and speed measurement under `tt serve` are still pending.
