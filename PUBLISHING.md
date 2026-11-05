# What lands in this repo

This repo holds only work that is ready to share. Experiments, raw runs and dead ends stay in the private lab repo.

A change qualifies only when all of the following hold:

1. **Reproducible from public sources.** Every source ref is pinned by commit or digest, and no step depends on a lab host.
2. **Gated.** Speed and accuracy claims cite a record, and the record says what was compared, with n. Every serving change has passed:
   - greedy equivalence
   - GSM8K, paired McNemar against the reference
   - long-context KV retrieval
3. **Scrubbed.** No internal hostnames, IPs, credentials, VPN details or lab paths.
4. **Licensed.** Third-party weights and code keep their licenses. Weights we publish are derived only from checkpoints whose licenses allow redistribution.
5. **Claims are like-for-like.** Any comparison with other hardware states the chips, batch, shapes and whether speculative decoding was on.

Each PR description links the lab issue or record that backs it.
