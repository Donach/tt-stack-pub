# tt 1.3.1 command reference

Taken from `--help` of every subcommand and from the source of `tenstorrent` 1.3.1.
Every leaf command also takes `--json`, `-q`, `-v`, `--no-color`.

Hidden commands: `tt smi` (same as `tt device top`), `tt train` and `tt compile`
(stubs, exit 7).

## Software

### `tt update [INSTALLER_VERSION]`

Converge tools and the system stack on the golden versions. See SKILL.md.

| Flag | Effect |
| --- | --- |
| `INSTALLER_VERSION` | Run this tt-installer release (for example `3.5.4`) instead of 3.6.3. Implies `--force`. No sha256 check. Minimum 3.0.0. |
| `--force` | Pass `--update-firmware=force` to install.sh: reflash and allow downgrades. |
| `-y`, `--yes` | Confirm a firmware update that can reset the cards. Needed without a TTY. |
| `--include-lazy` | Also install tt-inference-server and tt-studio. |
| `--dry-run` | Show the plan. Change nothing (it caches `golden.json`). |
| `--offline` | Use caches only. Skips the System phase. |

Plan actions: `install`, `upgrade`, `up-to-date`, `external` (a `TT_TOOL_BIN_*` or
config override owns the tool; tt does not touch it), `optional` (lazy and not installed),
`converge` (the system stack; install.sh decides).

Side effect: tt warns about old clones in `~/.local/lib/tt-inference-server` and
`~/.local/lib/tt-studio` from earlier install.sh runs. It does not delete them.

Before it runs, `tt update` offers to upgrade tt itself first (on a TTY).

### `tt self ...`

| Command | Effect |
| --- | --- |
| `tt self tools` | Table of managed tools: golden, installed, source, path. Read-only. |
| `tt self update [--check] [-y]` | Upgrade tt. Works for `uv tool`, pipx, or a venv that holds only tt. In a shared venv, user site or system site it prints the command instead. `-y` is needed without a TTY. |
| `tt self check-update` | Ask PyPI for the newest tt and cache the answer. |
| `tt self telemetry-id` | Print the anonymous install id. |
| `tt self send-telemetry` | Upload spooled telemetry events now. |

## Workloads

### `tt serve [MODEL] [-- ARGS]`

| Flag | Effect |
| --- | --- |
| `MODEL` | Catalog name (`Llama-3.1-8B-Instruct`) or bundle id (`namespace/name`). Omit it with a backend flag to get a numbered picker (TTY only). |
| `--inference-server` / `--studio` / `--model-manager` | Force one backend. At most one. |
| `--workflow server\|benchmarks\|evals` | tt-inference-server only. Default `server`. Studio and tt-model support `server` only. |
| `--device ID` | tt-inference-server device id, for example `p150`, `p300x2`, `n300`, `t3k`. Default: from the tt-smi snapshot. Ignored (warning) for studio and tt-model. |
| `--port N` | Host port. Default 20000, or the next free port. A port that you give and that is busy is an error. Ignored by studio. |
| `--offline` | Caches only. For a bundle, tt passes `--local-only` to tt-model. |
| `--force` | Serve on a board where tt records the model as failing. |
| `--dry-run` | Print the plan and the command. No install, no docker needed. |
| `--profile P` | Bundle: serve this profile. |
| `--detach` | Bundle: return when the container is up. |
| `--print` | Bundle: print the launch command and env only. |
| `--refresh` | Bundle: update to the newest Hub revision first. |
| `--no-update-check` | Bundle: no advisory about a newer revision. |
| `--no-weights` | Bundle: do not prefetch weights on the host. |
| `-y`, `--yes` | Bundle: serve an unverified bundle without asking. |
| `-- ARGS` | Bundle only: passed to `tt-model serve` and on to vLLM. For a catalog model, extra args are an error (exit 2). |

### `tt launch <client>`

Clients: `opencode`, `pi`, `aider`, `qwencode`, `hermes` (terminal) and `openwebui`,
`anythingllm` (web, run as containers).

| Flag | Effect |
| --- | --- |
| `--model M` | Which served model, if more than one runs. |
| `--port N` / `--url URL` | Where the model is. `--url` ends in `/v1`. |
| `--web-port N` | Host port for a web UI. Default 3000 or the next free port. |
| `--web` | Open the client's web UI instead of its TUI. |
| `--force` | Connect even if the model cannot call tools. |
| `-y`, `--no-exec`, `--dry-run` | Skip the prompt / prepare only / change nothing. |

Also: `tt launch list`, `tt launch stop <client>` (stop its web service, keep data),
`tt launch disconnect <client> [-y] [--dry-run]` (undo what tt configured).

### `tt agent [GOAL] [-- CLAUDE_ARGS]`

GOAL is `deploy`, `bringup` or `develop`. Flags: `--dry-run`, `--no-launch`, `-y`
(install Claude Code without asking). Marketplace source: config `agent.marketplace_source`
or `TT_AGENT_MARKETPLACE`.

## Devices

See the `tt-smi` skill for detail.

| Command | Runs | Notes |
| --- | --- | --- |
| `tt device status [--raw]` | `tt-smi -s -f <tmpfile>` | `--raw` prints tt-smi's own JSON. Exit 3 if the snapshot has no devices. |
| `tt device info [INDEX...]` | `tt-smi -s -f <tmpfile>` | PCIe, board id, firmware versions (`fw.*` rows). |
| `tt device reset [INDEX...] [-y]` | `sudo tt-smi -r [i,j]` | Stops all work on the cards. No index = all cards. |
| `tt device top` | `exec tt-smi` | Interactive TUI. Needs a TTY. |

## Models

The `tt-model` skill covers the bundle side of these commands.

| Command | Key flags | Notes |
| --- | --- | --- |
| `tt model list` | `--cached`, `--type llm\|vlm\|cnn\|embedding\|audio\|text_to_speech\|image\|video`, `--hw ID`, `--all`, `--catalog`, `--community`, `--include-unverified` | Without `--hw` it runs tt-smi to detect the board. |
| `tt model search [QUERY]` | `--catalog`, `--arch blackhole\|wormhole_b0`, `--limit N` (50) | Searches the HF Hub for bundles. |
| `tt model info NAME` | | Bundle: runs `tt-model info` if installed. |
| `tt model pull NAME` | `--bundle`, `--weights-only`, `--offline`, `--force`, `--no-weights` | Catalog model: weights into the HF cache. Any HF repo id works with `--weights-only`. |
| `tt model compile NAME` | | Stub. Exit 7. |
| `tt model serve` | | Same as `tt serve`. |
| `tt model stop [NAMES...]` | `--profile P`, `--studio` | `--studio` stops every studio model, then studio. |
| `tt model logs NAME` | `-f`, `--since 10m`, `--tail N`, `--profile P` | Catalog model: newest log in the tt-inference-server checkout `workflow_logs/`. |
| `tt model rm NAME` | `--include-weights`, `--keep-cache`, `--dry-run`, `-y` | Keeps weights unless `--include-weights`. |
| `tt model profiles NAME` | | Bundle only. |
| `tt model check [PROMPT]` | `--port`, `--url`, `--model`, `--print`, `--task`, `--tools/--no-tools`, `-o PATH` | Sends a request suited to the model. Unknown options go into the request body. `--print` shows the curl command. |
| `tt model login` | `--token T` | Writes the Hugging Face token store (same as `hf auth login`). |
| `tt model ps` | `-a`, `--no-probe`, `-n` | Needs docker or podman (exit 4 without). Exit 0 with an empty list when nothing runs. |
| `tt model publish NAME` / `unpublish NAME` | `-y` | Catalog listing of a pushed bundle. |
| `tt model package`, `package-thin`, `push` | all flags belong to tt-model | Passed to `tt-model` unchanged, `--help` too. Refused with `--offline` (exit 8). |

## Configuration

| Command | Notes |
| --- | --- |
| `tt config list [--sources]` | Effective values and their source (default or file). |
| `tt config get KEY` | Dotted key, for example `tools.sudo_command`. |
| `tt config set KEY VALUE` | Creates the file from a commented template on first write. Type is inferred. |
| `tt config sync [--dry-run]` | Add keys from newer tt versions. Additive only. |
| `tt config reset [-y]` | Replace the file with the template. Keeps a backup. |
| `tt config path` | Print the file path. |

## Troubleshooting

| Command | Notes |
| --- | --- |
| `tt report issue [-t TITLE] [--no-browser]` | Prefilled issue URL on `tenstorrent/tt-cli`. |
| `tt report bundle [-t TITLE] [-o PATH] [--no-open] [--mailto]` | Writes `tt-cli-logs-<ref>.tar.gz` and an `.eml`. Secrets are redacted; host names and paths stay. |
| `tt report feedback` | Open-ended feedback. |
