---
name: tt-bundle-authoring
description: Build a new Tenstorrent model bundle (tt-model v5.1 container package) with Nix, so that `tt serve <namespace/name> --profile <board>` serves it. Use when you add a model to tt-bundle/, write release.json or tt-model.yaml, name serve profiles (p150x2, p300x2, p100), set hardware and mesh_device, write the wire manifest tt_kernel_manifest.json, the model card, the OCI image layout, the container entrypoint, or validate a bundle before a push. House rule: build with Nix, not with `tt-model package`.
---

# tt-bundle-authoring: a servable bundle, built with Nix

A bundle that `tt serve` accepts is a directory with these files. `tt-model push` uploads
it unchanged (see the `tt-model-publish` skill).

```text
tt_kernel_manifest.json   wire manifest, schema_version "5.1", with a container block
README.md                 model card; its frontmatter gives the repo tags
image/                    OCI layout: oci-layout, index.json, blobs/sha256/*
code/                     browsable copy of the code inside the image (optional, recommended)
requirements.lock, LICENSE, NOTICE, provenance/   (optional, this repo ships them)
```

**House rule:** build every file with Nix. Do not run `tt-model package` or
`docker build`. Write the manifest and the card with tt-model's **own** Python code
(`ContainerManifest.validate_semantics`, `to_wire`, `render_model_card`), so the bundle
cannot drift from what tt-model reads. `tt-bundle/` in this repo is the worked example.

## Checklist: a new model servable by `tt serve ns/name --profile <board>`

1. **Bring up the model first.** Run it on the target board with the exact image, env
   and args you will ship. Record the measurements. Do not invent numbers for the card.
2. **Build the image with Nix** as an OCI layout. Pin every source by commit or digest.
   The image must:
   - run as any uid with no passwd entry (tt-model uses `--user <uid>:<gid>`);
   - keep every write on `/cache`, `/tensor-cache`, `/weight-cache`, `/hf`, or in a
     world-writable directory;
   - accept the launcher argv that tt-model sends (for `vllm-plugin`: `vllm serve <weights
     repo> --revision <sha> ... --port N`), or ship an entrypoint that maps it;
   - exec the server as PID 1, so `docker stop` SIGTERM closes the mesh;
   - contain `tt-smi` on PATH, for the reset after a forced stop;
   - read weights only from `/hf` (the host HF cache). Do not bake weights in.
3. **Tag the image** `tt-model/<name>:<first 12 hex of the config digest>`. Write it into
   `index.json` (`io.containerd.image.name: docker.io/<tag>`), the legacy `manifest.json`
   (`RepoTags`), and `container.image.tag`. Put the config digest into
   `container.image.digest`. If `skopeo` is on PATH, `tt-model pull` loads with
   `skopeo copy oci:<dir>:latest`, which needs `org.opencontainers.image.ref.name: latest`
   in `index.json`. Test the load with docker alone and with skopeo installed.
4. **Write the authored manifest** (the `tt-model.yaml` shape, as a dict) and load it
   with `ContainerManifest.model_validate(...)`, then `validate_semantics()`.
5. **Name one profile per board target**: `p150x2`, `p300x2`, `p100`. Give each profile
   its own `hardware` and `mesh_device`. Set `default_profile`. See "Profiles" below.
6. **Pin the weights**: `weights: {repo, revision: <40-hex sha>}`. Same for
   `auxiliary_weights`.
7. **Write the card** in `card:` with non-empty `performance` and `limitations` (needed
   for a catalog listing), plus `description`, `intended_use`, `quickstart`, `licensing`,
   and `license: {id, name, link}`. Quote measured numbers only, with their source.
8. **Render** `README.md` with `render_model_card(m, built)` and the wire manifest with
   `m.to_wire(image_tag=..., digest=..., built=..., code_dir="code", ...)`. Fill
   `built.repo` with the target repo id.
9. **Check offline** (no card, no docker): see "Verification" below.
10. **Check on docker without a card**: load the layout and run the entrypoint as a uid
    the image does not know, in a dry-run mode.
11. **Serve on the board, before any push**:
    `tt-model serve --port 8000 --profile <board> <dir>/tt_kernel_manifest.json`, then
    `tt-model check`, then `tt-model stop`. Do this for every profile you publish.
12. **Push** only when the user asks. Push private first, serve from the Hub with
    `tt serve ns/name --profile <board> --yes`, then publish.

## Profiles

```yaml
serve:                       # defaults for every profile
  block_size: 64
  capabilities: {tool_parser: hermes, reasoning_parser: qwen3}
  additional_config: {tt: {fabric_config: FABRIC_1D}}
  args: [--enable-prefix-caching]
serve_profiles:
  - {name: p150x2, hardware: p150x2, mesh_device: P150x2, max_num_seqs: 8,  max_model_len: 65536}
  - {name: p300x2, hardware: p300x2, mesh_device: P300x2, max_num_seqs: 32, max_model_len: 131072}
default_profile: p150x2
```

- Name a profile after the board target, so `--profile p150x2` reads as the hardware.
  Use a suffix for a second shape on the same board: `p150x2-throughput`.
- `hardware` grammar: `<board>[xN]`, board one of p100, p150, n150, e150 (1 chip), p300,
  n300 (2 chips). A revision letter is allowed (`p300c`). Box names (QB2, T3K) are refused.
- `mesh_device` must be a plugin preset (`P100`, `P150`, `P150x2`, `P300`, `P150x4`,
  `P300x2`, `QB2`, `P150x8`, `N150`, `N300`, `N150x4`, `T3K`, `TG`, `BH-Galaxy`) or a
  literal `"(rows, cols)"`.
- Cross-check: rows x cols of the mesh must equal the chips of `hardware`. `p150x2` with
  `P300` passes (2 = 2). `p300x2` with `P150x2` fails (4 ≠ 2).
- Merge: dicts merge; lists and scalars in a profile replace the default. A profile
  `args:` replaces all of `serve.args`. An empty value does not clear a default.
- `max_num_seqs` and `block_size` are required after the merge for the vLLM kinds.
- Two profiles that differ only in board can share one image. Kernels compile at launch.
- Only publish a profile you served on that board.

## Verification

Run from the directory that holds `stage/`, with a Python that has the pinned tt-model
(in this repo: `nix build -f tt-bundle python -o pyenv`, then `./pyenv/bin/python`).

```bash
./pyenv/bin/python -I - <<'EOF'
from pathlib import Path
from tt_kernel.manifest import Manifest
from tt_kernel.container_cli import is_package_dir
from tt_kernel.container_manifest import hardware_chip_count, parse_mesh_device
d = Path("stage")
m = Manifest.from_json((d / "tt_kernel_manifest.json").read_text())
assert m.schema_version == "5.1" and m.is_container and is_package_dir(d)
for n in m.container.profile_names():
    p = m.container.resolve_profile(n)
    r, c = parse_mesh_device(p.mesh_device)
    print(n, p.hardware, p.mesh_device, hardware_chip_count(p.hardware) == r * c, p.max_num_seqs, p.max_model_len)
print("default:", m.container.resolved_default())
EOF
tt-model profiles stage/tt_kernel_manifest.json
tt-model serve --print --port 8000 --profile p150x2 stage/tt_kernel_manifest.json
tt serve ns/name --profile p150x2 --port 8000 --dry-run --yes
```

Expected: every profile listed, `--print` shows `--publish 8000:8000`, the right
`MESH_DEVICE`, and the last token is your extra argument if you gave one.

## References

- [references/wire-manifest.md](references/wire-manifest.md): every wire field, which
  command reads it, and the validation rules.
- [references/this-repo-bundle.md](references/this-repo-bundle.md): how `tt-bundle/`
  builds the published bundle, and its gaps against `--profile p150x2`.
- Upstream (pinned source): `docs/container_packages.md`, `examples/container-example.yaml`,
  `src/tt_kernel/container_manifest.py`, `docs/cohost.md` (several models on one mesh),
  `docs/thin_packages.md` (v6, beta).
