# AGENTS.md — start here

You are an agent working on **tt-stack-pub**, the curated public version of a working Tenstorrent P150a prefill + RTX 3080 decode P/D stack for Qwen3.8-27B.

This repo has **one configuration** and no experiment history. Read these in order before touching hardware:

0. [`docs/deploy.md`](docs/deploy.md) — install from zero: hardware, weights, the NixOS modules in [`flake.nix`](flake.nix), `tt serve`, or scripts
1. [`docs/agent-guide.md`](docs/agent-guide.md) — the operational rules, exact order of bring-up, gates and rollback
2. [`docs/configuration.md`](docs/configuration.md) — every flag and env value, with the reason it is set
3. [`docs/architecture.md`](docs/architecture.md) — request flow, state handoff and route modes
4. [`docs/verification.md`](docs/verification.md) — what must pass before calling an installation healthy
5. [`docs/operation.md`](docs/operation.md) — health checks, TT-only rollback, router modes, failure recovery
6. [`docs/limitations.md`](docs/limitations.md) — known constraints; do not hide these in a demo
7. [`.claude/skills/`](.claude/skills/README.md) — how to use Tenstorrent's own tools (`tt`, `tt-model`, `tt-smi`, `tt-flash`, `tt-kmd`) and how to build and publish a `tt serve` bundle with Nix

## Non-negotiable rules

- **Never edit a config in place without saving a rollback copy.** The router, broker and decode config are a matched set: restore code + env together.
- **Start the broker before any decode consumer.** Broker and consumer share an abstract Unix socket and anonymous memfd arena; a broker restart without decode coordination wedges the pair.
- **TT and decode config must change one side at a time.** Keep TT healthy and in TT-only mode before touching decode; keep decode healthy before touching TT.
- **A `/health` 200 is not a correctness gate.** Verify a real completion through the router, the expected boot banners on every worker, model/template identity, and a tiny greedy parity fixture.
- **Never copy prompt/token logs off the serving host.** `--token-log` contains full prompt token IDs; treat as user traffic. Keep only aggregates.
- **Do not run untrusted model weights or a different checkpoint on one side only.** KV and GDN state layout depend on the exact checkpoint and template.
- **Never report a performance number without its record.** State exact flags, model, batch, context, sampling, concurrency and repetition count. The curated records live in [`benchmarks/`](benchmarks/).
- **Publish only through [`publish/`](publish/README.md).** Every TT configuration must start with `tt serve <ns>/<name> --profile <board>` and be built by Nix ([`PUBLISHING.md`](PUBLISHING.md) rule 7).
- **No TT+TT claim yet.** This repo is the proven TT+NV configuration. TT+TT is a target, not a delivered result.

## Build / change discipline

The Nix flake is the source of truth for builds. Build with `nix build .#<package>` and deploy with the NixOS modules. Do not install packages by hand on a NixOS host.


1. Change one thing at a time on a staging port or in a maintenance window.
2. Save the current `configs/` + runtime env before the change.
3. Assert the current boot's engagement banners on every worker — an old log line is not proof.
4. Run the gates in [`docs/verification.md`](docs/verification.md) on the exact changed build.
5. Roll back by restoring the paired files and restarting the affected side; verify with a routed completion.
6. Update the curated docs only after the gate passes; never leave a claimed configuration that was not run.
