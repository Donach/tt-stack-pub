# Verification gates

A fresh installation is not ready until every gate below passes on the exact released configuration. Health endpoints are necessary but not sufficient.

## Gate 0 — host-only checks

Before a hardware boot, run the public unit tests and flake checks that need no cards or GPUs:

```bash
nix build .#checks.x86_64-linux.pd-unit
```

The `pd-unit` check covers the wire codec and checksum, sender/receiver round trip, broker fail-closed behavior, layout and GDN state import, bfp frame slicing and CPU reference unpacking, routing policy, the live-check corpus, the vLLM 0.32 KV-event wire shape, and docs/config consistency.

## Gate 1 — boot identity and banners

On TT:

- `/health` 200, `/v1/models` lists `qwen3.8-27b-tt`.
- Current boot log has every banner in [`nix/tt/expected-banners.json`](../nix/tt/expected-banners.json) (the `ship-cdr8g-vision-pd-pfd` banners), including KV/device init self-tests exact, host-tier self-test exact, prefix cache engaged, `QWEN36_PD_EXPORT engaged: wire format v1`, the export cap `cap_mib=12288`, MTP export, `QWEN36_PD_VISUAL_EXPORT` when vision is enabled, and the self-tests of the fused prefill kernels (`QWEN36_GDN_TURBO`, `QWEN36_PREFILL_ATTN_GATE_FUSE`, `QWEN36_PREFILL_QK_NORM_ROPE_FUSE`) and `QWEN36_SDPA_QPAIR engaged`. The `tt-prefill` NixOS module checks this list after each boot.
- No `MUSTFAIL`/`self-test REFUSED`/stale-overlay lines.

On each RTX TP worker:

- `/health` 200, `/v1/models` lists `pdrtx`.
- Every banner in `EXPECT_BANNERS` is present in **this boot**:
  `RTXOPT_AR_PACE`, `RTXOPT_TOPK_GATHER`, `RTXOPT_EMBED_HOST`, `RTXOPT_LMHEAD_Q8`, `RTXOPT_DRAFT_HEAD_Q`, `RTXOPT_KV4_3D`, `RTXOPT_K8V4`, `RTXOPT_MARLIN_F16ACC=v3`, `RTXOPT_K8V4_FASTDEQ_F16`, `RTXOPT_SAMPLE_SPARSE`, `RTXOPT_FAST_DRAFT_TOPK`, `RTXOPT_AR_Q8`.
- The effective attention backend is TRITON_ATTN with `int4_per_token_head` KV (the last-wins args).

On broker/router:

- Broker log shows arena allocation and listening socket.
- Router `/health` reports RTX ready; `/router/stats` available and reports `kv_events` with `connected >= 1`, `index.seen: true` and `blocks > 0` after the first RTX request.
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

A change to the TT arm ships only when these four gates pass. The numerics gates run on the TT server directly, because the arm changes TT kernels; the last gate runs through the router.

- **Greedy equivalence** against a device reference from the previous TT arm on the same checkpoint: 12 prompts (8 at ~4k tokens, 4 at ~32k tokens), 128 output tokens, all in flight together, temperature 0. Pass: each stream is bit-exact, or its first divergence is a near-tie (gap between the two top log-probabilities ≤ 1.94).
- **GSM8K paired**: the first 120 items of the test split, T=1.0 / top_p 0.95 / top_k 20, thinking on, max_tokens 8192, fixed seeds, paired item by item with the previous arm. Fail when the items the previous arm got right and the new arm got wrong outnumber the reverse by 3 or more. Record the exact McNemar p-value too.
- **Long-context retrieval**: 16 needles per context at 16k, 32k, 64k, 128k and 196k, early and late depths, with trivial, corrupted-value and absent-key controls. Pass: every needle found (1.0), equal to the previous arm on the same documents.
- **A real completion through the router after the TT handoff**: a short text prompt, a long (≥32k) text prompt and an image prompt through `pd-router`, each with a TT export and an RTX decode, correct output, no handoff failure and no fallback.

Results for the current arm, 2026-12-21 ([record](../benchmarks/gates-2026-12-21.json)): equivalence 12/12 (1 bit-exact, 11 near-ties, largest gap 0.63); GSM8K 116/120 against 117/120 (2 against 1 discordant items, p = 1.0), PASS; retrieval 16/16 at all five contexts; three routed completions correct, 3 TT exports, 0 handoff failures.

For a fresh installation, also check:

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
