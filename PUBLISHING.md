# What lands in this repo

This repository is the curated public part of the private lab. It holds **only the single latest best-performing configuration we have successfully run**, plus the open code and instructions needed to reproduce and verify it. Experiments, raw runs, branch history, benchmark laboratories and dead ends stay private.

A change qualifies to land here only when all of the following hold:

1. **It is the current production configuration.** Not a candidate, not a historical lever, not an A/B arm. If it is not what is running and measured, it does not belong here.
2. **Reproducible from public sources or pinned references.** Every source ref is pinned by commit, tag or digest; no step depends on a lab hostname, private IP, credential or internal path. Operator-specific values belong in environment variables with clear examples.
3. **Gated.** Every speed or accuracy claim cites a sanitized record under `benchmarks/` that says what was measured, on what hardware/checkpoint, with batch, context, sampling, concurrency and repetitions. The correctness gates are:
   - greedy equivalence against a reference
   - GSM8K, paired against the reference
   - long-context KV/state retrieval
   - real completion through the router after handoff
4. **Scrubbed.** No internal hostnames, IPs, credentials, VPN details, private lab paths, or model-derived private fixtures.
5. **Licensed.** Third-party weights and code keep their licenses; we publish only weights derived from checkpoints whose licenses allow redistribution. References to public checkpoints are allowed; do not re-upload unlicensed weights.
6. **Like-for-like claims.** Any comparison states chips, parallelism, batch, context, sampling, checkpoint, speculative-decoding state and whether the workload was P/D or TT-only.

7. **Native Tenstorrent CLI and Nix.** Every published TT configuration is servable with Tenstorrent's own CLI as `tt serve <namespace>/<name> --profile <board>`, and every artifact is built by Nix. That means:
   - a `tt serve` bundle (tt-model schema 5.1) next to the image, built by `nix build`, never by `docker build` or by hand;
   - a bundle repo name without hardware in it; one profile per board target, named by its board label (`p150x2`, `p300x2`, `p100`, ...), with a `default_profile`;
   - a profile only for a board the configuration was gated on;
   - an entry in [`publish/targets.json`](publish/targets.json). `publish/publish.py` refuses a target or a bundle that breaks these rules.

## What not to add

- Experiment logs, branches, failed attempts, raw prompt/token logs, personal names, internal issue links
- Alternative configurations or tuning knobs not set in `configs/`
- Benchmarks on a different checkpoint presented as if they were this configuration
- TT+TT claims until that path is actually built and gated
