# tt-stack-pub

**One reproducible serving configuration for Qwen3.8-27B on Tenstorrent + NVIDIA: TT prefill, NV decode, open P/D handoff.**

This repository is the curated public output of the bitpartner `tt-stack` work. It contains only the **current best-performing configuration we actually run**, not the lab's experiments, history, or dead ends. The job of this repo is to let a third party — human or coding agent — stand up the same split stack from pinned sources and verify it against the same gates.

## The published configuration

| Role | Hardware | Software | What it does |
| --- | --- | --- | --- |
| **Prefill** | 2× Tenstorrent Blackhole P150a (32 GB each, TP=2, `P300` 1×2 mesh, one QSFP-DD cable), card firmware 19.17.2, tt-kmd 2.13.0 | TT vLLM image (`ghcr.io/donach/vllm-tt:k2-mr-pk3r-serve`, built from source in [`tt-image/`](tt-image/)), arm `ship-cdr8g-vision-pd-pfd`, 262k context, 8 sequences, bf8/bf4 KV, 52 GiB host KV tier, prefix caching | Reads prompts, keeps TT prefix state, exports attention KV + Gated DeltaNet state + MTP KV on request |
| **Interconnect** | Direct 40 GbE point-to-point link | Checksummed framed transport + bounded memfd broker arena | Moves ~1 GB per 32k-token cold handoff (~0.4 s); delta exports on prefix hits |
| **Decode** | 4× NVIDIA RTX 3080 10 GB (TP=4), P2P through a patched open NVIDIA driver | vLLM 0.32 + pinned RTX overlays (`rtx/rtxopt`), W4A16 int4 checkpoint, MTP K=3 probabilistic drafts, K8/bfp4 KV, 32 GiB CPU KV tier | Imports the TT state, decodes, streams tokens, and can prefill locally as fallback |
| **Router** | Decode host | `pd/router.py`, the handoff broker (`pd/broker.py`, `pd/wire.py`, ...) and the vLLM connector (`pd/tt_handoff_connector.py`, ...) | OpenAI-compatible endpoint. TT prefills every request; adaptive policy can keep work on TT; TT breaker/drain, a drain hold for planned TT stops, and TT-only fallback are built in |
| **Model** | Qwen3.8-27B architecture, 64 layers (48 Gated DeltaNet + 16 full attention) | Measured checkpoints: RTX `wasifb/ThinkingCap-Qwen3.8-27B-AutoRound-W4A16` @ `cbbc1a94ae04ac0d4b1a6af0883e33f8c12eb8e4` (W4A16 int4); TT `donach/ThinkingCap-Qwen3.8-27B-bfp4-GPTQ-tt` @ `53cb5fef0789a3cf0452553ecab080d76d25df36` (bfp4 GPTQ); MTP head on both | Same hybrid model on both sides; public base-model bundle also published at `donach/qwen3.8-27b-p150x2` |

Exact flags, environment, connector JSON and endpoints are in [`configs/`](configs/). The request path and design are in [`docs/architecture.md`](docs/architecture.md).

## Measured results

### Headline: realistic mixed load

These are the numbers that count. Many requests run at the same time: long agentic sessions with growing context (4.4k–126k tokens, median about 62k) and interactive chats. Prefill and decode compete for the hardware, as in real use. The run is a 15-minute window on 2026-12-13, with production traffic on the hosts too. It ran on the previous TT arm, `ship-cdr8g-vision-pd`; the current arm prefills faster (see below) and was not measured again under mixed load. Method and records: [`docs/benchmarking.md`](docs/benchmarking.md), [`benchmarks/`](benchmarks/).

| Workload / metric | Result |
| --- | ---: |
| Mixed agentic + interactive load, P/D split: completed / failed / timed out | **313 / 0 / 0** |
| Decode throughput per user, p50 / p10 | **175 / 121 tok/s** |
| Aggregate output, all users | **116 tok/s** |
| First-word latency p50 / p95 (excluding client queue) | **4.0 s / 47.8 s** |
| First-word latency p50 / p95 (including client queue) | **4.7 s / 75.0 s** |
| Owner SLO (first word ≤ 5 s and ≥ 70 tok/s) | **54%** |
| Same workload on the TT pair alone | 16 tok/s/user, 13 timeouts, 0.5% SLO |

The split is the point: the same Tenstorrent pair alone is a good prefill engine but a poor concurrent decode engine, while the 3080s decode far better when they are not also reading long prompts.

### Best case: one kind of load at a time

These show the ceiling, not normal use. Each one runs a single kind of load, so prefill and decode do not compete as they do above. Do not compare them with the mixed-load numbers.

| Best case | Result | Conditions |
| --- | ---: | --- |
| Single-user decode, 8k / 32k / 128k context | 240 / 245 / 196 tok/s | one request at a time, T=0.6 ([record](benchmarks/decode-vs-context-2026-12-15.json)) |
| Aggregate decode, 16 users | 1,255 tok/s | llm-inference-bench, context 0, T=0.6 ([record](benchmarks/localmaxxing-split-t06-2026-12-16.json)) |
| Cold TT prefill, 8k / 32k / 128k / 200k | 7.1k / 7.6k / 6.3k / 5.4k tok/s | one prompt at a time, current TT arm, n=1; +4.7 / +3.0 / +7.6 / +8.9% against the previous arm ([record](benchmarks/tt-prefill-cold-2026-12-21.json)) |
| Fastest single answer seen in production | 319 tok/s | telemetry record ([record](benchmarks/telemetry-records-2026-12-20.json)) |
| Peak decode seen, all RTX streams | 1,512 tok/s | telemetry record, 1 s window |

### Quality gates of the current configuration

Measured on 2026-12-21 on the current TT arm ([record](benchmarks/gates-2026-12-21.json); the gates are in [`docs/verification.md`](docs/verification.md)).

| Gate | Result |
| --- | --- |
| Greedy equivalence against the previous production TT arm, 12 prompts at 4k and 32k | PASS: 1 bit-exact, 11 first divergences at near-ties (top-2 log-probability gap ≤ 0.63) |
| GSM8K, first 120 items, T=1.0, thinking on, paired against the previous arm | 116/120 against 117/120; McNemar p = 1.0; PASS |
| Long-context retrieval, 16 needles each at 16k / 32k / 64k / 128k / 196k | 16/16 at every context, early and late half |
| Real completion through the router after the TT handoff (short text, 35k text, image) | 3/3 correct, 0 handoff failures, 0 fallbacks |

### Measure your own setup first

Run the same mixed-load benchmark against the server you use now, before you install anything from this repo. Then you have a baseline on your own hardware under the same load, and you can compare it with the split. One command: `nix run .#bench-mixed -- --url http://SERVER:PORT/v1 --model MODEL_NAME --config baseline`. See [`docs/benchmarking.md`](docs/benchmarking.md), and share your results with the "Benchmark result" issue template.

## Deploy it

Everything is declared in [`flake.nix`](flake.nix): the TT serving image, the decode Python environment, the native kernels, and NixOS modules for both hosts. [`docs/deploy.md`](docs/deploy.md) takes you from bare hardware to a routed completion:

```bash
# TT host (NixOS): driver, hugepages, weights, image and the prefill server
nixos-rebuild switch --flake .#<your-tt-host>        # start from examples/hosts/tt-host.nix
# decode host (NixOS): P2P driver, decode server, broker and router
nixos-rebuild switch --flake .#<your-decode-host>    # start from examples/hosts/decode-host.nix
```

The guide also covers Tenstorrent's own CLI (`tt serve`) on the TT host and a path without NixOS. Then run [`docs/verification.md`](docs/verification.md). For an agent, start at [`AGENTS.md`](AGENTS.md). For operators, [`docs/operation.md`](docs/operation.md) covers health, route modes, rollback and failure recovery.

## Repository layout

| Path | Contents |
| --- | --- |
| [`configs/`](configs/) | The single production configuration: TT env + args, RTX env + args + connector JSON, router/broker settings, model/source manifest |
| [`docs/`](docs/) | Architecture, configuration reference, bring-up, verification, operation, limitations, agentic guidance |
| [`benchmarks/`](benchmarks/) | Sanitized records from the published run, with method and commands |
| [`pd/`](pd/) | Open control plane, flat in this repository (`nix build .#pd-split` arranges it as `router/`, `transport/`, `connector/`, `guard/` for the services): `router.py`, adaptive policy/cost model, transport + broker, KV-events index, TT handoff connector. Wire contract: [`docs/pd-handoff.md`](docs/pd-handoff.md) |
| [`rtx/`](rtx/) | RTX decode overlays and native kernel sources used by the pinned profile |
| [`scripts/`](scripts/) | Launchers for hosts without NixOS, and health/smoke probes |
| [`flake.nix`](flake.nix), [`nix/`](nix/) | Packages, NixOS modules (`tt-host`, `tt-prefill`, `gpu-p2p`, `pd-decode`, `pd-link`) and their VM tests |
| [`examples/hosts/`](examples/hosts/) | Example NixOS configurations for the two hosts |
| [`tt-bundle/`](tt-bundle/) | The `tt serve` bundle of the TT prefill server, built with Nix |
| [`publish/`](publish/) | Publishing: one registry of images and bundles, built from the Nix cache on regular CI and pushed to GHCR and Hugging Face |
| [`tt-image/`](tt-image/) | From-source Nix build of the TT serving image, its pins and the draft-vocab builder |
| [`PUBLISHING.md`](PUBLISHING.md) | Rules for what may land in this repo |

## Scope and honesty

- This repository contains **one** configuration. Every flag in `configs/` is on for a reason; disabled experiments and historical levers are intentionally absent.
- The TT+NV stack is the proven configuration. A TT+TT target (Tenstorrent prefill + Tenstorrent decode) is the next port and is not claimed as working here.
- The measured checkpoint is named explicitly. The stack is checkpoint-agnostic only if both sides use the same architecture and compatible MTP/state layout; do not mix checkpoints or assume matching shapes prove state compatibility.
- The 3080 decode path has one known open regression: the mixed K8/V4 cache is good under P/D but standalone RTX-only concurrent decode still needs re-validation; the large earlier standalone collapse was thermally confounded. See [`docs/limitations.md`](docs/limitations.md).
- No benchmark number here is a projection or a simulator result. Third-party numbers, if linked, are marked as third-party.

## License

Apache-2.0 for this repository. Upstream components retain their own licenses; see [`NOTICE.md`](NOTICE.md) and each upstream source reference. Every public project we used or learned from is credited in [`CREDITS.md`](CREDITS.md).
