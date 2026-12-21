# Command tree: tt-model d121c509 and tt 1.3.1

Source: `--help` of the pinned tools and the pinned source
(`src/tt_kernel/cli.py`, `container_cli.py`; tt `commands/serve.py`,
`backends/serving/model_manager.py`). "Hidden" lists behavior that the help does not show.

Global `tt-model` options: `-v/--verbose` (full step output, tracebacks), `--no-color`,
`--version`. Errors exit 1. Usage errors exit 2. Ctrl-C while `serve` watches exits 130
and leaves the container running.

## Run a model

| Command | Main options | Hidden |
|---|---|---|
| `tt-model serve <id\|manifest.json>` | `--print --local-only --force --arch --no-update-check --profile --detach --no-weights --port --name --device-id --refresh` | Auto-pulls a container package on first use. Unknown args after the id go to the server argv. `<id>@<rev>` pins a revision. Refuses the authoring `tt-model.yaml`. `--force`/`--arch` do nothing for a container package. Watch limit 4 h (`TT_MODEL_READY_TIMEOUT`). |
| `tt-model check [prompt]` | `--print --model --base-url --name --task --tools/--no-tools --api-key -o` | Unknown options go into the request body. Base URL default `http://localhost:20000` (`TT_MODEL_BASE_URL`). `TT_MODEL_API_KEY` sets a bearer token. |
| `tt-model stop <target>` | `--profile --name` | No `--profile`: stops every running profile and instance of the model. After a SIGKILL it runs `tt-smi -r all` inside the bundle image (`--entrypoint tt-smi`). |
| `tt-model logs <target>` | `-f --profile --name` | Picks the default profile first, then other running profiles. |
| `tt-model ps` | `--json` | Lists tt-model containers and v5/v6 bundle processes. |
| `tt-model deploy up\|down\|status <file>` | `up --print --keep-going` | `up` stops all instances if one fails, unless `--keep-going` (then exit 1). See upstream `docs/multi_model.md`. |

## Get models

| Command | Main options | Hidden |
|---|---|---|
| `tt-model pull <id>` | `--force --arch --models-dir --with-weights` | Container: loads the image into docker, writes `~/.cache/tt-model/pulled/<ns>__<name>/tt_kernel_manifest.json` and an `installed.json` entry. No card needed. No arch check. |
| `tt-model info <id>` | `--arch` | Reads the Hub manifest. Prints JSON, then the verdict: arch mismatch is fatal, too few chips is a warning. |
| `tt-model list` | | Last column says whether each install can serve now (image present). |
| `tt-model search [q]` | `--limit --catalog --arch --json` | Filters on the repo tag `tt-model-cache`; `--catalog` adds `tt-model-catalog`. |
| `tt-model profiles <target>` | | Target must be pulled, or a manifest path. |

## Publish models

See the `tt-model-publish` skill: `push`, `publish`, `unpublish`, `verify`, `unverify`.
`package --container <yaml>` builds with `docker build` (the house rule is to build with
Nix instead: see `tt-bundle-authoring`). `package` without `--container` is the v5 path.
`package-thin` is v6, marked beta and unsupported.

## Environment and maintenance

| Command | Hidden |
|---|---|
| `tt-model login [--token]` | Uses the `huggingface_hub` token store, shared with `hf auth login`. |
| `tt-model rm <id> [--all -y --keep-cache --include-weights]` | Container: removes containers, image (kept if another pulled package uses the tag), pulled manifest, `installed.json` entry, `~/.cache/tt-model/<name>/`, and the package snapshot in the HF cache. Weights stay unless `--include-weights`. |
| `tt-model version` | Prints `0.1.0` for the pinned commit. |

## tt wrapper (tt 1.3.1)

`tt serve <model>` routes a `namespace/name` that no catalog knows to tt-model.
`--model-manager` forces that route.

| tt option | Becomes |
|---|---|
| `--port N` | `--port N` |
| `--profile X` | `--profile X` |
| `--print`, `--detach`, `--refresh`, `--no-update-check`, `--no-weights` | same flag |
| `--offline` | `--local-only` |
| unknown args, and args after `--` | appended after the tt-model flags |
| `--device` | ignored, with a warning |
| `--yes` | consumed by tt: skip the unverified-bundle prompt |
| `--dry-run` | prints the plan and the tt-model argv; runs nothing |
| `--workflow benchmarks\|evals` | refused: tt-model serves only a server |

Real argv in watch mode: `tt-model --verbose serve <id> --detach [--local-only] [--port N] <serve flags> <extra args>`
with `TT_MODEL_PROGRESS=ndjson`, `TT_MODEL_NO_PIN=1`, `PYTHONUNBUFFERED=1` and `HF_HOME`
set from tt's config (`paths.hf_model_cache_directory`, else `HF_HOME`, else
`~/.cache/huggingface`). tt seeds `HF_TOKEN` from the HF login store if the shell has none.

`tt model ...` subcommands for bundles:

| tt | tt-model call | Note |
|---|---|---|
| `tt model pull <id>` | `pull <id> --with-weights` | Weights by default; `--no-weights` drops them. `--bundle` / `--weights-only` force the kind. |
| `tt model info <id>` | `info <id>` | Only if tt-model is installed; else the catalog row. |
| `tt model profiles <id>` | `profiles <id>` | Needs tt-model installed and the bundle pulled. |
| `tt model stop <id> [--profile]` | `stop` | |
| `tt model logs <id> [-f --profile]` | `logs` | |
| `tt model rm <id> [--keep-cache --include-weights --dry-run -y]` | `rm` | |
| `tt model check` | `check --base-url ...` | |
| `tt model login` | `login` | |
| `tt model search` | `search --json` | |
| `tt model publish <id> [-y]` | `publish` | tt asks before it makes a private repo public. |
| `tt model unpublish <id>` | `unpublish` | |
| `tt model package`, `package-thin`, `push` | passthrough | Every flag is tt-model's own. |
| `tt model list [--community --include-unverified --hw p150x2]` | none (tt reads the Hub and its curated list) | Default shows verified bundles only. |

tt exit codes: 0 OK, 1 error, 2 usage, 3 no devices, 4 tool missing, 5 tool failed,
6 needs sudo, 7 unsupported, 8 offline, 9 config, 130 interrupted.
