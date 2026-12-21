# This repo's bundle (`tt-bundle/`) and what `--profile p150x2` needs

Bundle: `donach/thinkingcap-qwen3.8-27b-tt`, profile `p150x2` (public, listed in the
catalog, not verified). It replaces `donach/thinkingcap-qwen3.8-27b-pd-prefill-p150x2`
(profile `b8-262k`), which stays on the Hub with a pointer to the new name. The "Today"
output below was taken on the old bundle, before the rename. The facts below were read from the public manifest, the
`tt-bundle/` sources, and runs of the pinned `tt-model` and `tt`.

## How it is built

| Step | File | What it does |
|---|---|---|
| inputs | `release.json` | name, repo, weights pin, hardware, mesh, profile name, memory policy, card text |
| inputs | `configs/tt-serving.env`, `configs/tt-serving.args.json` | the production env and vLLM args (one source of truth) |
| `serving` | `mkbundle.py serving` | writes `serving.json`: env with placeholders, args, memory policy |
| `image` | `mkbundle.py image` | base image `tt-image` `image-serve` (blobs symlinked) + one adapter layer: `/opt/tt-bundle/{entrypoint.py,serving.json}`, `/opt/tt-metal-src` dirs mode 0777; Entrypoint = adapter; tag `tt-model/<name>:<config12>` |
| `bundle` | `mkbundle.py bundle` | `authored_manifest()` dict → `ContainerManifest.validate_semantics()` → `render_model_card()` and `to_wire()`; copies `code/`, `requirements.lock`, `provenance/`, LICENSE, NOTICE; symlinks `image/` |
| checks | `validate.py`, `test_entrypoint.py`, `nix/tests/tt-bundle.nix` | tt-model reads the manifest; OCI digests; the composed launch equals the production command; scrub; `tt-model serve --print` and `tt serve --dry-run` |
| docker | `docker_check.py` | `oci.load`, then the entrypoint as a stranger uid with `TT_BUNDLE_DRY_RUN=1` |

```bash
nix build -f tt-bundle bundle -o result-bundle     # needs the tt-image build (hours, about 120 GB)
nix build -f tt-bundle validate -L                 # must end "0 FAIL"
nix build .#checks.x86_64-linux.tt-bundle          # stub image; no card, docker or network
```

The entrypoint (`entrypoint.py`) turns tt-model's `vllm serve <repo> ... --port N` into
the production `python3 -m vllm.entrypoints.openai.api_server --model <snapshot> ...`.
It removes `--pd-decode=HOST[:PORT]` and `--host-kv-gib=auto|N` from the argv. It exits
97 for a bad launch or missing weights and 98 for too little RAM. Launch args that differ
from production come after the production args, so they win.

## Today

```text
$ tt-model profiles <manifest>
  • b8-262k (default)  p150x2 · P300  seqs 8 · len 262144
$ tt-model serve --print <manifest> --profile p150x2
no serve profile named 'p150x2'; available: b8-262k        (exit 1)
```

`hardware: p150x2` with `mesh_device: P300` is deliberate: production runs
`MESH_DEVICE=P300` on two P150 cards. The cross-check passes (2 chips = 1x2 mesh).

## Gaps, in order of effect

1. **Profile name (fixed by the rename).** The old bundle's only profile is `b8-262k`. `--profile p150x2` fails. Fix:
   set `release.json` `serve.profile` to `p150x2`. Keep the description. The container
   name becomes `tt-model-<name>-p150x2`. Rebuild, validate, serve on the board, push.
2. **One profile only.** `mkbundle.authored_manifest` writes one profile with no
   `hardware` or `mesh_device` of its own, and `validate.py` asserts exactly one. To add
   `p300x2` or another board: make `release.json` hold a list of profiles, each with
   `hardware`, `mesh_device` and its own measured limits, and change `validate.py`.
3. **The entrypoint ignores the profile's mesh.** `serving.json` env comes from
   `configs/tt-serving.env`, which sets `MESH_DEVICE=P300`. The entrypoint writes that
   env over the container env, so a second profile's `MESH_DEVICE` is lost. The tensor
   cache key is fixed too (`<rev12>-p300` from `mesh_key`). Fix before a second board:
   take `MESH_DEVICE` from the launch env and derive the cache key from it.
4. **Unverified.** `tt serve` asks for confirmation, and a script needs `--yes`.
   `tt model list` hides the bundle unless `--include-unverified`. Only a Tenstorrent
   review (`tt-model verify`, a copy under `Tenstorrent/`) or the curated list in `tt`
   changes this.
5. **Not served on cards through `tt serve`.** `docs/deploy.md` says path B is "Not
   tested on cards". The card says no speed is claimed under `tt serve`. Serve
   `--profile p150x2` on two P150 cards and gate it before a claim.
6. **skopeo load.** `image/index.json` has `org.opencontainers.image.ref.name` =
   `763210aa142b`. On a host with `skopeo` on PATH, `tt-model pull` runs
   `skopeo copy oci:<dir>:latest ...`. A local test with skopeo and an index like ours
   failed: `no descriptor found for reference "latest"`. Docker-only hosts are not
   affected. Possible fix (not verified with docker): set `ref.name` to `latest` and keep
   `io.containerd.image.name` and `manifest.json` `RepoTags` for docker. Update
   `validate.py` and test both load paths in `docker_check.py`.
7. **No tt-smi in the image (likely).** `tt-image` `venv-lock.json` has no `tt-smi`.
   After a SIGKILL, `tt-model stop` runs `tt-smi -r all` in the bundle image, which then
   fails. Check: `docker run --rm --entrypoint tt-smi <tag> --version`. Fix: add tt-smi
   to the image, or tell users to reset with the host `tt-smi`.
8. **Single-chip profile path.** For a 1-chip profile tt-model sets
   `TT_MESH_GRAPH_DESC_PATH` under `/opt/tt-metal/...`. This image has tt-metal at
   `/opt/tt-metal-src`. A future `p150` or `p100` profile must set the variable in its env.
9. **Publish pipeline (fixed).** `publish/` builds and pushes the bundle on CI; see
   `publish/README.md`. A manual `tt-model push` is for a private test only.
10. **Repo name (fixed).** The id no longer names a board. Boards are profiles.
    `publish.py` refuses a bundle repo id that ends in a board label.

## Rename the profile: exact steps

1. Edit `tt-bundle/release.json`: `"profile": "p150x2"`.
2. `nix build .#checks.x86_64-linux.tt-bundle -L` and `nix build -f tt-bundle validate -L`.
3. `tt-model profiles result-bundle/tt_kernel_manifest.json` shows `p150x2 (default)`.
4. On two P150 cards: `cp -rL result-bundle stage && chmod -R u+w stage`, then
   `tt-model serve --port 8000 --profile p150x2 stage/tt_kernel_manifest.json`,
   `tt-model check "hello" --base-url http://127.0.0.1:8000`, `tt-model stop stage/tt_kernel_manifest.json`.
5. Push only when the owner asks (`tt-model-publish` skill). The repo is listed, so the
   push keeps the listing and needs the card sections, which it has.
6. Users who pulled the old revision get the new profile only after
   `tt-model pull ns/name` or `serve --refresh`.
