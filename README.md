# tt-stack-pub

Recipes for serving LLMs on Tenstorrent Blackhole hardware, from the bitpartner tt-stack lab. Everything here is reproducible and was checked by a correctness gate.

**Status: work in progress, nothing is released yet.**

## First target: Qwen3.8-27B on 2× P150a (TP=2)

- Hardware: two cabled Blackhole P150a cards on a 1×2 mesh at tensor-parallel 2.
- Serving: vLLM with the TT plugin, 262k context, up to 8 concurrent users, and MTP self-speculative decoding.
- Weights: GPTQ-quantised onto the Blackhole bfp4 grid from the Apache-2.0 base checkpoint.

The model bundle, recipe and benchmark numbers will land under `models/qwen3.8-27b-p150x2/`, `docs/` and `benchmarks/` once each passes its gate.

## Layout

| Path | Contents |
|---|---|
| `models/<model>-<hardware>/` | `tt-model.yaml` bundle (tt-model-manager), model card, limits |
| `benchmarks/` | Published benchmark records, with method and the exact command used |
| `docs/` | Hardware and host setup, what the build changes, correctness gates |

See [PUBLISHING.md](PUBLISHING.md) for what qualifies to land here.
