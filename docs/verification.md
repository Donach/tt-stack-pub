# Verification gates

A fresh installation is not ready until every gate below passes on the exact released configuration. Health endpoints are necessary but not sufficient.

## Gate 1 — boot identity and banners

On TT:

- `/health` 200, `/v1/models` lists `qwen3.8-27b-tt`.
- Current boot log has the `ship-cdr8g-vision-pd` expected banners, including KV/device init self-tests exact, host-tier self-test exact, prefix cache engaged, `QWEN36_PD_EXPORT engaged: wire format v1`, MTP export, `QWEN36_PD_VISUAL_EXPORT` when vision is enabled.
- No `MUSTFAIL`/`self-test REFUSED`/stale-overlay lines.

On each RTX TP worker:

- `/health` 200, `/v1/models` lists `pdrtx`.
- Every banner in `EXPECT_BANNERS` is present in **this boot**:
  `RTXOPT_AR_PACE`, `RTXOPT_TOPK_GATHER`, `RTXOPT_EMBED_HOST`, `RTXOPT_LMHEAD_Q8`, `RTXOPT_DRAFT_HEAD_Q`, `RTXOPT_KV4_3D`, `RTXOPT_K8V4`, `RTXOPT_MARLIN_F16ACC=v3`, `RTXOPT_K8V4_FASTDEQ_F16`, `RTXOPT_SAMPLE_SPARSE`, `RTXOPT_FAST_DRAFT_TOPK`, `RTXOPT_AR_Q8`.
- The effective attention backend is TRITON_ATTN with `int4_per_token_head` KV (the last-wins args).

On broker/router:

- Broker log shows arena allocation and listening socket.
- Router `/health` reports RTX ready; `/router/stats` available.
- Router config shows the intended route mode and policy (do not infer from `/health` alone).

## Gate 2 — tokenizer/template identity

Before trusting handoff, compare router tokenization (chat template applied to chat roles, system merge, tool-call normalization, reasoning field precedence) against the decode engine's `/tokenize` on representative payloads. Token IDs must match exactly.

## Gate 3 — handoff correctness

Run through the router, not just direct endpoints:

1. Cold prompt (no shared prefix): TT prefill → complete export → import → decode.
2. Repeated same-head prompt: delta export with attention hit; no unnecessary fills.
3. Forced-cold request with an unrelated prefix.
4. Eviction-triggered fill: evict part of the promised prefix on decode; connector requests an allowlisted fill and merges it.
5. Failed import: corrupt/refuse import; verify `kv_load_failure_policy=recompute` recomputes and returns correct output (not garbage).
6. MTP KV import: verify draft-layer KV is installed and output matches reference.
7. Long prompt (≥32k) and a prefix resume.
8. Vision path (if enabled): PNG and MP4 with text before/after the 2048-token boundary; compare standalone TT, standalone RTX and split outputs.

For each, check: HTTP 200, router log route/handoff stage times, connector import success without `recompute`, broker release of the handoff, no partial-state silent reuse.

## Gate 4 — model quality

On the exact released combination, through the router with P/D enabled:

- **Greedy equivalence** against the reference engine on a fixture set including long/chunked prompts.
- **GSM8K** (canonical test set, greedy, first 60 items, max_tokens 2048) with paired comparison against reference; record per-item correctness and McNemar.
- **Long-context retrieval** at 16k and 32k (early and late evidence), pass fraction must be 1.0 or documented bar.
- **Agent sessions**: multi-turn sessions with shared prefixes; recall/reasoning quality and wall time recorded.
- **Tool/reasoning parsing** (if used): qwen3 reasoning parser and qwen3_xml tool parser smoke tests; prompt-logprob requests must be rejected by the guard.

## Gate 5 — route modes

- P/D normal: routed completion goes through TT → RTX; log shows handoff and RTX decode.
- TT-only: switch router to TT-only; completion served end to end by TT; no export path required.
- Restore P/D: health checks + completion + current-boot banners; `decode.env` label and env match saved state.
- TT breaker: simulate TT unavailability; requests route to RTX or fail only when no route exists; breaker closes and reopens correctly.

## Gate 6 — performance protocol (only if claiming numbers)

Run the public suite ([benchmarking.md](benchmarking.md)) from a client machine that reaches the router. Replace `ROUTER` with the router address.

1. Check the suite offline. Expect `bench-check: ok`.

   ```sh
   nix build .#checks.x86_64-linux.bench -L
   ```

2. Run the dry run. Expect a table with no errors and no timeouts.

   ```sh
   nix run .#bench-mock
   ```

3. Measure the baseline (the server you compare with), then the split. Keep the default flags.

   ```sh
   nix run .#bench-mixed -- --url http://BASELINE:8000/v1 --model MODEL_NAME --config baseline
   nix run .#bench-mixed -- --url http://ROUTER:8790/v1 --model qwen3.8-27b-tt --config pd-split \
     --pd-state http://ROUTER:8790/router/stats
   ```

4. Optional best case: the decode matrix at T=0.6, direct to the router (not through a gateway).

   ```sh
   nix run .#bench-localmaxxing -- --url http://ROUTER:8790 --model qwen3.8-27b-tt --temperature 0.6 --out matrix.json
   ```

5. Sanitize every file that you publish, then check it.

   ```sh
   nix run .#bench-sanitize -- results/pd-split-TIME.summary.json
   nix run .#bench-sanitize -- --check results/pd-split-TIME.summary.shared.json
   nix run .#bench-table -- results/*.summary.shared.json
   ```

Pass criteria for a published mixed-load number: `pool_content_sha256` is `c1230331db73ca09f865aba032687dbb861a0ffbafcfee518ca6ce5123e78392`, the trace hash is `9120a865930c7f80`, `max_inflight_cap` is 8, the sampling is T=1.0 / top_p 0.95 / top_k 20, and `--check` prints `ok`.

Record with every claim: hardware, checkpoint revision, exact config, TP/mesh, `max_num_seqs`, max context, block size, sampling (T/top_p/top_k/min_p), speculative decoding on/off, prompt/context lengths, output lengths, concurrency, cold vs shared-prefix cache state, repetitions, errors/timeouts, actual routes (`pd_route_delta_whole_run`), PP tok/s, TG tok/s per user, TTFT p50/p95 and makespan/TTLT, and whether other traffic shared the hosts. Separate computed prefill from effective cached throughput. Publish only sanitized summaries under [`benchmarks/`](../benchmarks/); keep `*.requests.jsonl` and `*.pdstate.jsonl` on the host.

## Gate 7 — rollback rehearsal

Before enabling public traffic, practice:

1. Copy current config/launcher/worker files to a timestamped backup.
2. Switch router to TT-only; verify completion.
3. Restore saved P/D config and decode code; restart in order (broker → decode → router); verify routed completion and banners.

A rollback that was never tested is not a rollback.
