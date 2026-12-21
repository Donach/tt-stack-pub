# Wire manifest `tt_kernel_manifest.json` (schema 5.1)

Source: pinned tt-model `manifest.py` (`Manifest`, `ContainerSpec`, `ServeSettings`,
`ServeProfile`, `CardSpec`, `ImageRef`) and `container_manifest.py` (authoring and checks).
The authored file (`tt-model.yaml`, or a dict in Nix) is not published. `to_wire()` turns
it into this JSON.

`Manifest.from_json` refuses a `schema_version` outside `{"5", "5.1", "6"}`.

## Top level

| Field | Value | Read by |
|---|---|---|
| `schema_version` | `"5.1"` (a string) | every command |
| `name` | safe slug `[a-z0-9][a-z0-9._-]*` | container name `tt-model-<name>-<profile>`, cache dir `~/.cache/tt-model/<name>/` |
| `arch` | `blackhole` or `wormhole_b0` | `info` verdict (fatal on mismatch); tags |
| `device_count` | chips of the **default** profile's `hardware` | `info` verdict (warning if the host has fewer) |
| `tt_metal_version` | free text | card, `tt serve --dry-run` |
| `producer` | `{tt_kernel_version, created_at, hostname}` | display only |
| `weights` | `{repo_id, revision, allow_patterns, ignore_patterns, repo_type}` | prefetch, `HF_MODEL`, `--revision` |
| `auxiliary_weights` | list, same shape | prefetch, `TT_AUXILIARY_WEIGHTS` |
| `container` | the block below; present means "container package" | `pull`, `serve`, `push` |

## `container`

| Field | Value | Notes |
|---|---|---|
| `image` | `{registry, repository, tag, digest}` | `registry: "hf"` = blobs under `image/` in the repo. Any other value = `docker pull <registry>/<repository>@<digest>`. `tag` = `tt-model/<name>:<12 hex>`. `digest` = image config digest; `pull` compares it with what docker holds. |
| `kind` | `vllm-plugin` (default), `vllm-fork`, `tt-dit-server`, `http-server`, `cohost` | picks the launcher: argv, env, ready line |
| `runtime` | kind-specific dict | `vllm-plugin` keys: `vllm`, `plugin`, `extra_models_dir`, `lock`, `wheels`, `overrides` (build inputs, recorded only) |
| `serve` | `ServeSettings`: defaults for every profile | see below |
| `serve_profiles` | list of `ServeProfile` (`ServeSettings` + `name`, `description`) | never empty on the wire; a flat manifest gets one profile `default` |
| `default_profile` | profile name | required with more than one profile; else the first profile |
| `code_dir` | `"code"` | browsable copy of the image code |
| `verify` | list of Python statements | run at build time by `package`; not run at serve |
| `built` | provenance dict | `built.repo` is the default `push` target |
| `card` | `CardSpec` | `publish` reads it; null on old bundles |

## `ServeSettings` (and every profile)

`extra="forbid"`: an unknown key fails at load.

| Field | Effect at serve (vLLM kinds) |
|---|---|
| `hardware` | board label, chip count, card text, repo tag |
| `mesh_device` | `MESH_DEVICE` env |
| `port` | **not** the host port (tt-model uses 20000+ or `--port`) |
| `max_model_len` | `--max-model-len` |
| `max_num_seqs` | `--max-num-seqs` (required) |
| `block_size` | `--block-size` (required) |
| `server_timeout` | `--server-timeout` for `vllm-fork` only; ignored by `vllm-plugin` |
| `capabilities` | `tool_parser` → `--enable-auto-tool-choice --tool-call-parser X`; `reasoning_parser` → `--reasoning_parser Y`; also the `tt.model.*` labels and `check` |
| `additional_config` | `--additional-config <json>` |
| `args` | strings or `[flag, value]` pairs, appended before `--port` |
| `env` | `--env K=V`, after `MESH_DEVICE` and `HF_MODEL`, so it can override them |

`tt-dit-server`, `http-server` and `cohost` need only `hardware` and `mesh_device`.

## Checks at load (`validate_semantics`)

- `schema` is `"5.1"`; `arch` is known; `kind` is known.
- `source:` is present for kinds that build tt-metal. A Nix build that only records
  provenance must still give `source.tt_metal`, `code`, `ubuntu`, `python`.
- `repo` and every weights repo are `org/name`. No duplicate weights repos.
- Profile names are unique. `default_profile` exists.
- Per merged profile: required fields set; `mesh_device` parses; `hardware` parses to
  at least 1 chip; mesh chips equal hardware chips.
- Kind checks (`vllm-plugin`): exactly one of `runtime.vllm.{version, wheel, path}`;
  exactly one plugin source; `extra_models_dir` inside `source.code`; no unknown
  `runtime` key.
- Card: `license.id` is a Hub id or `other` (then `name` is required). Unknown card keys
  fail.

## Card fields (render order)

`attribution`, `description`, `intended_use`, `prerequisites`, `quickstart`, `usage`,
`performance`, `limitations`, `licensing`, `related`, plus frontmatter `license`,
`pipeline_tag`, `base_model`. `performance` and `limitations` render as "not provided"
when empty, and a catalog listing refuses them empty.

The generated card always contains `tt serve <repo>` (default port 20000) and
`tt-model serve <repo>`. Put the `--port` and `--profile` commands your users need in
`card.quickstart`.

## Labels the image should carry

tt-model's own Dockerfile sets these. A Nix image may set them too; `serve` adds its own
container labels anyway:
`org.tenstorrent.tt-model=<name>`, `org.tenstorrent.tt-model.tt-metal=<describe>`,
`org.opencontainers.image.revision=<tt-metal sha>`.
