# Published benchmark records

These are sanitized summaries of the single latest published run of the configuration in [`configs/`](../configs/). They are not a generic benchmark suite and they are tied to the named checkpoint, hardware, flags and sampling.

## Files

| File | What it records |
| --- | --- |
| `mixed-load-split-2026-12-13.json` | 15-minute mixed agentic + interactive window through the P/D split |
| `mixed-load-tt-only-2026-12-13.json` | Same workload and hardware with TT serving both prefill and decode (fallback reference) |
| `tt-prefill-2026-12-14.json` | Cold and prefix-warm prefill sweep on the TT host, 1k to 200k tokens |
| `warm-prefix-2026-12-14.json` | Server-side prefill floor with a cached 4k/75k prefix plus small new-token deltas |

## Method (mixed load, 2026-12-13)

- Model: `qwen3.8-27b-tt` through the gateway; sampling T=1.0, top_p 0.95, top_k 20.
- **Agentic load:** seeded agentic sessions at 2 sessions/min, 20–100k-token growing contexts, reasoning + tool-style output; 60 s warm-up, 15 min measured, 120 s drain.
- **Interactive load:** Poisson arrivals, one request per ~20 s, 200–2,000-token fresh prompts, 300 output tokens.
- Maximum 8 requests in flight (client-side cap shared by both classes). `ttft_s` is measured from request send; `ttft_incl_queue_s` includes time queued in the client.
- Owner SLO target: first word ≤ 5 s **and** ≥ 70 tok/s within the response.
- Live production traffic overlapped the window; treats `mixed-load` as a realistic shared-host measurement, not an isolated lab benchmark.
- Records are sanitized summaries: endpoint URLs and internal routing counters are stripped.

## Method (TT prefill, 2026-12-14)

- Engine: TT vLLM directly on the prefill host, `qwen3.8-27b-tt`, 2× P150a TP=2, `ship-cdr8g-vision-pd` configuration, prefix caching on, 262k max context.
- Token-id prompts from a random corpus; `max_tokens=1`, streaming. Waited for `running=0, waiting=0` before each shot.
- `prefill_tok_s_server_median_clean` uses vLLM's server prefill-time counter delta on clean shots (counter moved by exactly one); `prefill_tok_s_from_ttft_median_all` includes HTTP and one decode step.
- Warm arm sends a shared prefix once, then prefix + new fresh tokens.
- Clean-shot counts are small (n=1–3 per cell); treat tails as directional. Live traffic overlapped some shots.

## Reading the numbers

- **P/D split, mixed load:** 313/313 requests completed, 0 timeouts, decode per-user p50 175 tok/s, aggregate ~116 tok/s, first-word p50 4.0 s (p95 47.8 s excluding client queue), owner SLO 54%.
- **TT-only, same load:** 197/210 completed, 13 timeouts, decode per-user p50 16 tok/s, owner SLO 0.5%. The TT pair is a strong prefill engine but a poor concurrent decode engine.
- **TT cold prefill:** ~5.0k tok/s at 1k, ~7.7k at 4k–16k, ~7.3k at 32k, ~6.8k at 65k, ~5.8k at 131k, ~4.9k at 200k (median clean server-side where available, else TTFT-derived).
- No simulator or projected number is included. Third-party comparisons, when linked elsewhere, are marked third-party.

## Reproducing a measurement

Use the commands in [`docs/verification.md`](../docs/verification.md) Gate 6. Record exact config, image digest, model revision, flags, sampling, concurrency, context/output lengths, cold vs prefix-cache state, route counts and repetitions. Keep raw logs on the host; publish only sanitized aggregates.
