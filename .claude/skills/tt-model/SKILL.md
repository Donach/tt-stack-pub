---
name: tt-model
description: Serve, inspect, pull, stop and remove Tenstorrent model bundles (tt-model v5.1 container packages on Hugging Face) with `tt serve <namespace/name>` or `tt-model serve`. Use for tt serve of a bundle id, --profile, tt model profiles, tt-model pull/info/list/ps/logs/stop/rm/check, serve --print, the docker run that tt-model composes, weights prefetch, ports, chips, caches, offline serving, verified or unverified bundles. Not for publishing (use tt-model-publish) or for building a bundle (use tt-bundle-authoring). For the tt CLI itself, devices and firmware, use tt-cli.
---

# tt-model: serve and manage model bundles

`tt-model` (repo `tenstorrent/tt-model-manager`, Python package `tt_kernel`) serves
model **bundles**. A bundle is a Hugging Face (HF) model repo that holds
`tt_kernel_manifest.json`. This repo uses the **v5.1 container package**:

- an OCI image (the whole platform: OS, tt-metal, vLLM, plugin, model code), stored as
  blobs under `image/` in the repo, or as a pointer to a registry;
- a **weights pointer** (HF repo id plus a pinned revision), never baked in;
- a **launch config**: `container.serve` defaults plus named `serve_profiles`.

`tt serve <namespace/name>` (the `tt` CLI, package `tenstorrent`) is a thin wrapper. It
calls `tt-model --verbose serve <id> --detach ...` and follows the container log itself.

## Use the pinned tools

In this repo, run the pinned versions from the flake. Do not install them by hand.

```bash
nix run .#tt-model -- --help          # tt-model d121c509 (reports version 0.1.0)
nix run .#tt-cli -- serve --help      # tt 1.3.1, wired to the tt-model above
```

The `tt-cli` wrapper sets `TT_TOOL_BIN_TT_MODEL` to the pinned tt-model, so `tt` does
not download tt-model at run time.

## Serve a bundle

```bash
tt serve ns/name --port 8000                          # default profile
tt serve ns/name --profile p150x2 --port 8000         # a named profile
tt serve ns/name --port 8000 -- --max-model-len 4096  # args after `--` go to tt-model, then to the server
tt serve ns/name --dry-run                            # show the tt-model argv, run nothing
tt serve ns/name --print                              # tt-model prints the full docker run argv
tt serve ns/name --yes                                # needed in scripts for an unverified bundle

tt-model serve --port 8000 ns/name                    # without tt
tt-model serve --port 8000 ns/name@<sha>              # a pinned bundle revision
tt-model serve --print --port 8000 path/to/tt_kernel_manifest.json   # a local, unpushed build
```

Rules that the help text does not show:

- **Port.** Without `--port`, the host port is 20000, or the next free port. The
  manifest `serve.port` is never used for the host. Give `--port` when a client expects a
  fixed port.
- **`--port` position.** For `tt-model`, give `--port` as an option, not after `--`.
  `tt-model serve <id> -- --port 9000` stops with exit 1, because docker must publish the
  same port.
- **`--device` is ignored for bundles.** `tt serve --device p300x2 ns/name` only warns.
  Select the board configuration with `--profile`.
- **Unverified bundles ask first.** `tt serve` asks for confirmation when the bundle is not
  verified. Without a terminal, or with `--json`/`--quiet`, it stops with exit 2 unless
  you give `--yes`. `--print` does not ask.
- **A wrong profile fails early.** `--profile x` is checked against the Hub manifest before
  the image and weights download. Error: `no serve profile named 'x'; available: ...`.
- **Container-only options.** `--profile`, `--device-id`, `--name`, `--detach`,
  `--no-weights` act only on v5.1 container packages.

## Profiles

```bash
tt-model profiles ns/name                       # needs a pulled bundle, or a manifest path
tt-model profiles path/to/tt_kernel_manifest.json
tt model profiles ns/name                       # tt wrapper; needs tt-model installed and the bundle pulled
```

Output shape: `• <name> (default)  <hardware> · <mesh_device>  seqs <n> · len <n>`.

Resolution, from `manifest.py` `ContainerSpec.resolve_profile`:

1. No `--profile`: use `default_profile`, else the first profile.
2. Deep-merge the profile over `container.serve`. Dicts merge key by key. Lists (`args`)
   and scalars replace the default. An empty or null value in the profile does not clear
   the default.
3. The chip count comes from the merged `hardware` label (`p150x2` = 2 chips,
   `p300x2` = 4 chips). `serve` gives the container exactly that many free chips.

## Inspect, pull, list, stop, remove

```bash
tt-model info ns/name          # Hub manifest JSON + compatibility verdict (arch, chip count)
tt-model pull ns/name          # image only; add --with-weights for the weights
tt model pull ns/name          # tt wrapper: weights too, unless --no-weights
tt-model list                  # installed bundles and whether each can serve now
tt-model ps [--json]           # running model servers: chips, endpoint, status
tt-model logs ns/name -f       # docker logs of the running container
tt-model check "hello"         # a request that suits the model (default base URL :20000)
tt-model check "hello" --base-url http://127.0.0.1:8000
tt-model stop ns/name          # SIGTERM, 120 s grace; resets the chips if docker must SIGKILL
tt-model rm ns/name            # containers, image, pulled manifest, caches, package snapshot
tt-model rm ns/name --keep-cache --include-weights
```

`pull` and `serve` do not check the arch or chip count for a container package. Only
`info` prints that verdict. Run `tt-model info` before you serve on a new host.

## Verify a serve

1. Wait for the ready line. For a vLLM kind it is `Application startup complete`. A first
   boot compiles kernels and converts weights. It can take much longer than later boots.
2. Send a request: `tt-model check "Say hello." --base-url http://127.0.0.1:<port>`.
3. If the manifest declares `capabilities.tool_parser`, send a real `tools` request.
   Pass: `finish_reason` is `tool_calls`.
4. Stop with `tt-model stop`. Never use `docker kill`: it leaves the chips dirty.

## Pitfalls

- `tt serve --offline` becomes `tt-model serve --local-only`. The bundle must be pulled
  and the weights must be in the HF cache.
- `tt-model serve` does **not** print an update advisory for a container package. Only
  `--refresh` picks up a newer revision. The upstream docs say otherwise; the code does not.
- `--no-update-check` has no effect on a container package.
- A `docker image rm` of a pulled image is repaired on the next `serve`: it re-pulls the
  recorded revision.
- If `skopeo` is on PATH, `pull` loads the image with `skopeo copy oci:<dir>:latest`. The
  OCI index must then carry the annotation `org.opencontainers.image.ref.name: latest`, or
  the load fails with `no descriptor found for reference "latest"`.

## References

- [references/command-tree.md](references/command-tree.md): every `tt-model` and
  `tt model` subcommand, with the facts the help hides.
- [references/serve-internals.md](references/serve-internals.md): the `docker run`
  argv, mounts, caches, environment variables, weights prefetch, chip pick, exit codes.
- Upstream docs (pinned source): `docs/container_packages.md`, `docs/cli.md`,
  `docs/E2E_RECIPE_V5.1.md`, `docs/multi_model.md` (`tt-model deploy`).
