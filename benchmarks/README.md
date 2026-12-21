# Published benchmark records

These are sanitized summaries of runs of the configuration in [`configs/`](../configs/). They are tied to the named checkpoint, hardware, flags and sampling. To measure your own setup with the same mixed load, use the public suite in [`bench/`](../bench/) and read [`docs/benchmarking.md`](../docs/benchmarking.md).

The current TT arm is `ship-cdr8g-vision-pd-pfd` (2026-12-21). `tt-prefill-cold-2026-12-21.json` and `gates-2026-12-21.json` measure that arm. The older records measure the previous TT arm, `ship-cdr8g-vision-pd`, with the same RTX decode and router. The current arm changes only TT prefill kernels, so the RTX decode records still describe the decode side. They were not measured again on the current arm.

The mixed-load records are the headline, realistic measurement. The decode-vs-context, decode-matrix and prefill records are **best case**: one test type, light controlled load. The telemetry file holds best observed production values, not a controlled benchmark.

## Files

| File | What it records |
| --- | --- |
| `tt-prefill-cold-2026-12-21.json` | Current TT arm: B=1 true-cold prefill at 8k to 200k tokens, against the previous TT arm on the same cards |
| `gates-2026-12-21.json` | Current TT arm: the four quality gates (greedy equivalence, GSM8K paired, long-context retrieval, a real completion through the router) and TT host memory |
| `mixed-load-split-2026-12-13.json` | 15-minute mixed agentic + interactive window through the P/D split |
| `mixed-load-tt-only-2026-12-13.json` | Same workload and hardware with TT serving both prefill and decode (fallback reference) |
| `tt-prefill-2026-12-14.json` | Previous TT arm: cold and prefix-warm prefill sweep on the TT host, 1k to 200k tokens |
| `warm-prefix-2026-12-14.json` | Server-side prefill floor with a cached 4k/75k prefix plus small new-token deltas |
| `decode-vs-context-2026-12-15.json` | Best case: single-user decode speed at ~8k to ~200k context, T=0.6, through the gateway |
| `localmaxxing-split-t06-2026-12-16.json` | Best case: llm-inference-bench decode matrix (1–16 users × 0–128k context) and prefill, T=0.6, direct to the router |
| `localmaxxing-split-t0-2026-12-16.json` | Same matrix at T=0; 11 of 30 cells voided by the repetition guard |
| `telemetry-records-2026-12-20.json` | Production telemetry records, best observed, not a controlled benchmark; spans configurations since November 2026 |

## Method (current TT arm, 2026-12-21)

- Hardware: 2× P150a TP=2, card firmware 19.17.2, tt-kmd 2.13.0. Image layers 1–21 as in `tt-image/pins.json`, with the serving files of this repository. The checkpoint is the one in `configs/manifest.json`.
- Prefill: TT vLLM directly, one request at a time (B=1), salted prompts (no prefix reuse), greedy, 1024 output tokens with `ignore_eos`. PP = requested context / time to first token. n=1 for the current arm, n=2 for the previous arm. The previous arm ran on 2026-12-20, before the card firmware update, so the deltas include the firmware change.
- Gates: the server was booted with `--max_num_seqs 8`. The sampling, fixtures and pass rules of each gate are in the record. The equivalence and GSM8K controls were captured on 2026-11-16 from the then-production TT arm on the same checkpoint.
- Host addresses, host names and run directories are stripped.

## Method (mixed load, 2026-12-13)

- Model: `qwen3.8-27b-tt` through the gateway; sampling T=1.0, top_p 0.95, top_k 20.
- **Agentic load:** seeded agentic sessions at 2 sessions/min, growing contexts of 4.4k–126k tokens (median ~62k), reasoning + tool-style output; 60 s warm-up, 15 min measured, 120 s drain. Trace: [`bench/traces/trace-r2-w960-s20261101.json`](../bench/traces/trace-r2-w960-s20261101.json); session shape of the agentic-pd-v1 profile (percentiles in `bench/traffic_lib.py`).
- **Token pool:** these runs used our private token pool (same document lengths as the public pool in `bench/`, different text). A rerun with the public pool on our hardware is pending.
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

## Method (best-case decode, 2026-12-15 and 2026-12-16)

- Hardware and configuration: the P/D split in `configs/` (2× P150a prefill, 4× RTX 3080 decode, W4A16 int4, MTP K=3, `--max-num-seqs 8`).
- Decode vs context: one request at a time, fresh salted prompt (no prefix reuse), forced 700 output tokens, T=0.6, thinking on, through the gateway; decode tok/s = (completion_tokens − 1) / (last − first token time), with completion_tokens from the final usage block. n = 2–4 per band.
- Decode matrix: llm-inference-bench v0.7.7 (`llm_decode_bench.py` sha256 `12ff2328…1dbe`, no license file upstream, not redistributed), concurrency 1–16 × context 0–128k, 30 s cells, direct to the P/D router so tokens come from server usage stats. "capacity_limited" and "loop_void" cells carry no value.
- Live production traffic overlapped every run. Endpoint addresses and host names are stripped.
- Not included: values without a raw record or without recorded sampling.

## Reading the numbers

- **P/D split, mixed load:** 313/313 requests completed, 0 timeouts, decode per-user p50 175 tok/s, aggregate ~116 tok/s, first-word p50 4.0 s (p95 47.8 s excluding client queue), owner SLO 54%.
- **TT-only, same load:** 197/210 completed, 13 timeouts, decode per-user p50 16 tok/s, owner SLO 0.5%. The TT pair is a strong prefill engine but a poor concurrent decode engine.
- **Single-user decode (best case, T=0.6):** median 240 / 245 / 201 / 196 / 156 tok/s at ~8k / ~32k / ~64k / ~128k / ~200k context.
- **Decode matrix (best case, T=0.6):** highest aggregate 1,255 tok/s at 16 users, context 0 (79 tok/s per user); one user 207 tok/s at context 0, 211 tok/s at 4k.
- **TT cold prefill, current arm (B=1, n=1):** 7,093 / 7,598 / 6,268 / 5,441 tok/s at 8k / 32k / 131k / 200k (TTFT 1.2 / 4.3 / 20.9 / 36.9 s). Against the previous arm: +4.7 / +3.0 / +7.6 / +8.9% PP; TT decode step time +0.9 / +4.2 / −0.9 / −5.6%.
- **Quality gates, current arm:** greedy equivalence 12/12 pass (1 bit-exact, 11 first divergences at a top-2 log-probability gap ≤ 0.63); GSM8K 116/120 against 117/120 for the control, paired McNemar p = 1.0, PASS; retrieval 16/16 needles at 16k, 32k, 64k, 128k and 196k; three completions through the router (short text, 35k text, image) correct with no handoff failure.
- **TT cold prefill, previous arm:** ~5.0k tok/s at 1k, ~7.7k at 4k–16k, ~7.3k at 32k, ~6.8k at 65k, ~5.8k at 131k, ~4.9k at 200k (median clean server-side where available, else TTFT-derived).
- No simulator or projected number is included. Third-party comparisons, when linked elsewhere, are marked third-party.

## Reproducing a measurement

Use the commands in [`docs/verification.md`](../docs/verification.md) Gate 6 and [`docs/benchmarking.md`](../docs/benchmarking.md). Record exact config, image digest, model revision, flags, sampling, concurrency, context/output lengths, cold vs prefix-cache state, route counts and repetitions. Keep raw logs on the host; publish only sanitized aggregates.
