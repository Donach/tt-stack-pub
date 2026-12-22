# Architecture

## One sentence

Two Blackhole P150a cards read the prompt; a direct 40 GbE link and a bounded shared-memory broker carry attention KV, Gated DeltaNet recurrent/convolution state and MTP-layer KV to four RTX 3080 cards, which write the reply; an OpenAI-compatible router chooses the route and keeps a TT-only fallback.

## Diagram

```text
client
  |
  v
gateway (optional) ----> pd-router :8790
                          |        |
              TT handoff  |        |  adaptive TT direct / TT-only fallback
                          v        v
                 TT host :8000     +--> RTX :8765 (TP=4, MTP)
                 (2x P150a, TP=2)       ^
                          |             |
                          |  TCP :18731 |  local abstract unix socket
                          +----------> broker (memfd arena)
                                         |
                                  TTHandoffConnector
                                  (validate, unpack, import)
```

## Roles

### TT prefill host

- 2× Blackhole P150a, 32 GB GDDR6 each, 110 usable Tensix cores per card, TP=2 over a `(1,2)` mesh (`P300`), one QSFP-DD cable training 2 links.
- Runs `ghcr.io/donach/vllm-tt:k2-mr-pk3r-serve` (production: `vllm-tt:k2-mr-pk3r` plus overlay and file mounts, same content), arm `ship-cdr8g-vision-pd-pfd`. Card firmware 19.17.2, `tt-kmd` 2.13.0.
- Keeps its own hybrid prefix cache: align mode, block 2048, GDN snapshots at prefill chunk boundaries, MTP page table shifted past hit blocks.
- Device KV pool 750,000 tokens; 52 GiB host KV tier; 8 concurrent sequences; 262,144 max context.
- Exports **at a request boundary**: attention K/V (bf8 K / bf4 V), Gated DeltaNet recurrent and conv state, and MTP-layer K/V.
- Can serve end to end on its own (TT-only fallback); it is slower per user under mixed load, but it is a valid rollback and a correctness reference.

### Decode host

- 4× RTX 3080 10 GB, TP=4, with FlashInfer PCIe-IPC all-reduce.
- Runs vLLM 0.32 with the pinned RTX overlays in [`rtx/rtxopt/`](../rtx/rtxopt/): W4A16 int4 checkpoint, MTP K=3 probabilistic drafts, K8/bfp4 mixed attention cache, 32 GiB CPU KV offload, host embedding, shared int8 lm_head/draft head where configured.
- Imports TT's state through `TTHandoffConnector` composed in a `MultiConnector` with `PrivateCPUOffloadingSpec`.
- `kv_load_failure_policy=recompute`: a failed import re-prefills locally instead of trusting incomplete state.
- Can prefill locally as fallback (for TT failure or incomplete handoff); this is a fallback, not the steady-state route.

### Broker

- TCP receiver on the decode host (`18731`), anonymous `memfd` arena sized by `PD_ARENA_MB` (24 GiB in production), and an abstract Unix socket (`@pd-handoff`) for local decode workers.
- Frames are checksummed; the ring is bounded; buffers stay pinned until all consumer ranks release them.
- Not a model server. It holds state for the duration of a handoff and then frees it.

### Router

- `pd/router.py`: OpenAI-compatible `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/router/stats`.
- Tokenizes with the decode checkpoint's HF tokenizer/template; tracks per-session prefixes, TT queue, live capacity and estimated output length.
- **Steady-state policy (this config):** `--threshold 0` sends every eligible text request to TT for prefill; `--handoff-mode n1` (TT computes all but the last token; the last token is computed on decode); `--export-prefix delta` sends only the attention span the decode GPU is expected to lack, plus the full GDN state; `--rtx-local-delta 0`; one TT prefill in flight, shortest-job-first queue; adaptive decode placement with prefix awareness; TT breaker and drain; vision split enabled with TT-direct fallback.
- A handoff failure before the first byte falls back to the route policy; a decode import failure recomputes. The client request should never fail because a handoff failed.

## State handoff semantics

The full public protocol and layout contract is in [`pd-handoff.md`](pd-handoff.md). In short:

- **Attention KV** is paged and re-laid out (TT bfp8/bfp4 tiles → decode K8/bfp4 views). Full and delta exports are supported.
- **GDN state** is a fixed-size recurrent state plus causal-conv state per sequence; it must be imported at the same token position as the attention prefix.
- **MTP KV** is the draft layer's cache; the decode side needs it warmed to match the prefill position.
- **n1**: TT executes the prompt minus its final token; decode computes the final token and samples the first output. This avoids a decode-side re-prefill of an 833–1664-token checkpoint tail that would otherwise stall all concurrent decoders.
- **Delta export**: router takes the decode GPU's resident attention prefix from vLLM KV events (`--kv-events-endpoint`; `pd/kv_events.py`), subtracts the margin and floors to TT block 2048; before the first event or without KV events it falls back to the LRU tracker estimate. The connector verifies the actual hit and requests a bounded fill if eviction invalidated the estimate. Failed fills recompute.

## Route modes

| Mode | Route | Use |
| --- | --- | --- |
| P/D (default) | TT prefill → broker → RTX decode; adaptive may keep a request on TT when RTX is saturated and TT has no prefill queued | Steady state |
| TT-only | Router `--tt-only` or direct gateway to TT `:8000` | Rollback, TT maintenance reference, full fallback |
| RTX-only | Direct decode host control alias / API | Decode maintenance / standalone decode diagnosis; **mixed K8/V4 concurrent decode is not yet re-validated standalone** |
| Vision split | TT prefill with visual N-1 export → RTX decode; on failure before first byte, TT end-to-end if `--vision-tt-direct` | Image/video requests in the current arm |

## Why the split exists

The TT pair is an excellent prefill engine (~7.7k tok/s cold at 4–16k) but under mixed concurrent agent + interactive load its per-user decode falls to ~16 tok/s with 13 timeouts in the published window. The 3080s decode the same model at ~175 tok/s/user when they are not also reading long prompts. The split isolates the jobs. See [`benchmarks/`](../benchmarks/).
