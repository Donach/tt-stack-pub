# tt-stack-pub

**One reproducible serving configuration for Qwen3.8-27B on Tenstorrent + NVIDIA: TT prefill, NV decode, open P/D handoff.**

This repository is the curated public output of the bitpartner `tt-stack` work. It contains only the **current best-performing configuration we actually run**, not the lab's experiments, history, or dead ends. The job of this repo is to let a third party — human or coding agent — stand up the same split stack from pinned sources and verify it against the same gates.

## The published configuration

| Role | Hardware | Software | What it does |
| --- | --- | --- | --- |
| **Prefill** | 2× Tenstorrent Blackhole P150a (32 GB each, TP=2, `P300` 1×2 mesh, one QSFP-DD cable) | TT vLLM image (`ghcr.io/donach/vllm-tt:k2-mr-pk3r-serve`, built from source in [`tt-image/`](tt-image/)), arm `ship-cdr8g-vision-pd`, 262k context, 8 sequences, bf8/bf4 KV, 52 GiB host KV tier, prefix caching | Reads prompts, keeps TT prefix state, exports attention KV + Gated DeltaNet state + MTP KV on request |
| **Interconnect** | Direct 40 GbE point-to-point link | Checksummed framed transport + bounded memfd broker arena | Moves ~1 GB per 32k-token cold handoff (~0.4 s); delta exports on prefix hits |
| **Decode** | 4× NVIDIA RTX 3080 10 GB (TP=4) | vLLM 0.32 + pinned RTX overlays (`rtx/rtxopt`), W4A16 int4 checkpoint, MTP K=3 probabilistic drafts, K8/bfp4 KV, 32 GiB CPU KV tier | Imports the TT state, decodes, streams tokens, and can prefill locally as fallback |
| **Router** | Decode host | `pd/router.py` + `pd/transport` + `pd/connector` | OpenAI-compatible endpoint. TT prefills every request; adaptive policy can keep work on TT; TT breaker/drain and TT-only fallback are built in |
| **Model** | Qwen3.8-27B architecture, 64 layers (48 Gated DeltaNet + 16 full attention) | Measured checkpoint: `wasifb/ThinkingCap-Qwen3.8-27B-AutoRound-W4A16` @ `cbbc1a94ae04ac0d4b1a6af0883e33f8c12eb8e4`; TT packed G2 bfp4, RTX W4A16 int4, MTP head | Same hybrid model on both sides; public base-model bundle also published at `donach/qwen3.8-27b-p150x2` |

Exact flags, environment, connector JSON and endpoints are in [`configs/`](configs/). The request path and design are in [`docs/architecture.md`](docs/architecture.md).

## Measured results (latest published run)

All numbers below are from the running production configuration, recorded with the exact commands and conditions in [`benchmarks/`](benchmarks/). They are **this** checkpoint and **this** hardware, not a general benchmark.

| Workload / metric | Result |
| --- | ---: |
| Mixed agentic + interactive load, P/D split: completed / failed / timed out | **313 / 0 / 0** |
| Decode throughput per user, p50 / p10 | **175 / 121 tok/s** |
| Aggregate output, all users | **116 tok/s** |
| First-word latency p50 / p95 (excluding client queue) | **4.0 s / 47.8 s** |
| First-word latency p50 / p95 (including client queue) | **4.7 s / 75.0 s** |
| Owner SLO (first word ≤ 5 s and ≥ 70 tok/s) | **54%** |
| Same workload on the TT pair alone | 16 tok/s/user, 13 timeouts, 0.5% SLO |
| Cold TT prefill, unique prompts, 4k / 32k / 128k / 200k | **7.7k / 7.3k / 5.8k / 4.9k tok/s** |

The split is the point: the same Tenstorrent pair alone is a good prefill engine but a poor concurrent decode engine, while the 3080s decode far better when they are not also reading long prompts.

## Quick start

```bash
# 1. Read the one configuration
less docs/configuration.md

# 2. Follow the agentic bring-up
less docs/agent-guide.md

# 3. Run the verification checklist
less docs/verification.md
```

For an agent, start at [`AGENTS.md`](AGENTS.md) or [`docs/agent-guide.md`](docs/agent-guide.md). For operators, [`docs/operation.md`](docs/operation.md) covers health, route modes, rollback and failure recovery.

## Repository layout

| Path | Contents |
| --- | --- |
| [`configs/`](configs/) | The single production configuration: TT env + args, RTX env + args + connector JSON, router/broker settings, model/source manifest |
| [`docs/`](docs/) | Architecture, configuration reference, bring-up, verification, operation, limitations, agentic guidance |
| [`benchmarks/`](benchmarks/) | Sanitized records from the published run, with method and commands |
| [`pd/`](pd/) | Open control plane: `router.py`, adaptive policy/cost model, transport + broker, TT handoff connector |
| [`rtx/`](rtx/) | RTX decode overlays and native kernel sources used by the pinned profile |
| [`scripts/`](scripts/) | Clean launchers and health/smoke probes for a fresh installation |
| [`tt-image/`](tt-image/) | From-source Nix build of the TT serving image, its pins and the draft-vocab builder |
| [`PUBLISHING.md`](PUBLISHING.md) | Rules for what may land in this repo |

## Scope and honesty

- This repository contains **one** configuration. Every flag in `configs/` is on for a reason; disabled experiments and historical levers are intentionally absent.
- The TT+NV stack is the proven configuration. A TT+TT target (Tenstorrent prefill + Tenstorrent decode) is the next port and is not claimed as working here.
- The measured checkpoint is named explicitly. The stack is checkpoint-agnostic only if both sides use the same architecture and compatible MTP/state layout; do not mix checkpoints or assume matching shapes prove state compatibility.
- The 3080 decode path has one known open regression: the mixed K8/V4 cache is good under P/D but standalone RTX-only concurrent decode still needs re-validation. See [`docs/limitations.md`](docs/limitations.md).
- No benchmark number here is a projection or a simulator result. Third-party numbers, if linked, are marked as third-party.

## License

Apache-2.0 for this repository. Upstream components retain their own licenses; see [`NOTICE.md`](NOTICE.md) and each upstream source reference.
