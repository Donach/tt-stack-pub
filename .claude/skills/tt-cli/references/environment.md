# tt 1.3.1: files, environment variables, config keys

All facts come from the `tenstorrent` 1.3.1 source.

## Where tt writes

tt uses the XDG directories (platformdirs, app name `tenstorrent`). On Linux:

| Item | Default path | Override |
| --- | --- | --- |
| Config file | `~/.config/tenstorrent/config.toml` | `TT_CONFIG_DIR` |
| Data dir | `~/.local/share/tenstorrent/` | `TT_DATA_DIR` |
| Cache dir | `~/.cache/tenstorrent/` | `TT_CACHE_DIR` |

In the data dir:

| Path | Content |
| --- | --- |
| `tools/` | One venv per uv-installed tool (`UV_TOOL_DIR`). Also `tools/tt-inference-server-<tag>/src` (git checkout) and `venv/`. |
| `bin/` | Entry points of the uv tools (`UV_TOOL_BIN_DIR`). tt calls them by absolute path. It does not change your `PATH`. |
| `installed.toml` | What tt installed: tool, version, path. |
| `golden.json` | Cached golden versions, keyed by the pinned tag. A cache for another tag is ignored. |
| `installers/tt-installer-<ver>.sh` | The downloaded install.sh. |
| `installer-work/` | Working directory for install.sh. |
| `logs/` | Run logs of wrapped tools and crash logs. Mode 0700/0600. tt keeps the last 20. |
| `telemetry.toml`, `telemetry/` | Telemetry id, consent flag, event spool. |
| `self-update.toml` | Last PyPI version check. |

Other places that the wrapped tools use:

| Path | Who writes it |
| --- | --- |
| `~/.tenstorrent-venv/` | tt-installer (tt-smi, tt-flash). tt uses it as a fallback for tt-smi and tt-flash only. |
| `~/.cache/huggingface/` (or `HF_HOME`, or config `paths.hf_model_cache_directory`) | Weights. Shared by `tt model pull`, tt-inference-server (`--host-hf-cache`) and tt-model (`HF_HOME`). |
| `<tt-inference-server checkout>/.env` | tt-inference-server. tt writes `HF_TOKEN=...` into it (mode 0600) if the file is empty. |
| `<tt-inference-server checkout>/workflow_logs/` | Server logs that `tt model logs` reads. |
| `~/.tt-studio/` (`TT_STUDIO_HOME`) | TT-Studio compose files, `.env`, logs. |
| `~/data/tt-cache/` (config `paths.preloaded_volume_directory`) | Optional pre-seeded tt-inference-server volumes, `volume_id_<impl>-<model>-v<version>`. |
| `~/tt_smi_logs/` | tt-smi, when you run `tt-smi -f` without a file name. |

## Tool resolution

For each managed tool tt looks in this order. The first hit wins.

1. `TT_TOOL_BIN_<NAME>`: the name in upper case, `-` changed to `_`.
   Examples: `TT_TOOL_BIN_TT_SMI`, `TT_TOOL_BIN_TT_FLASH`, `TT_TOOL_BIN_TT_MODEL`,
   `TT_TOOL_BIN_TT_STUDIO`, `TT_TOOL_BIN_TT_INSTALLER`, `TT_TOOL_BIN_TT_INFERENCE_SERVER`
   (path to `run.py`).
2. Config `tools.override.<name>`: `tt config set tools.override.tt-smi /run/current-system/sw/bin/tt-smi`.
3. `installed.toml` (what `tt update` or first use installed).
4. `~/.tenstorrent-venv/bin/<tool>`, for tt-smi and tt-flash only.

Missing everywhere: exit 4 with "Run `tt update`".

Rules:

- An env or config override is "external". `tt update` does not install or upgrade it.
- A tool found only in `~/.tenstorrent-venv` is reinstalled at the golden pin by the next
  command that needs it (`ensure`).
- If the golden pin changes (new tt), tt reinstalls a stale tool on next use.

On a NixOS host from this repo, set these so tt downloads nothing that Nix provides:

```bash
export TT_TOOL_BIN_TT_SMI=/run/current-system/sw/bin/tt-smi   # tt-host module installs it
# TT_TOOL_BIN_TT_MODEL is already set by `nix run .#tt-cli`
```

## Environment variables

| Variable | Effect |
| --- | --- |
| `TT_CONFIG_DIR`, `TT_DATA_DIR`, `TT_CACHE_DIR` | Move tt's directories. |
| `TT_TOOL_BIN_<NAME>` | Use this binary for a managed tool. |
| `TT_GOLDEN_PATH` | Use a local `golden.json` (air-gapped hosts). |
| `TT_MANIFEST_PATH` | Use another `supplement.toml` (tool pins). |
| `TT_MODEL_SUPPORT_PATH` | Use another model catalog file. |
| `TT_COMMUNITY_CATALOG_PATH` | Use another curated bundle list. |
| `TT_UV_BIN` | Use this `uv` binary. Default: the `uv` wheel that ships with tt. |
| `TT_NO_PAGER=1`, `TT_PAGER`, `PAGER` | Pager control. |
| `NO_COLOR` | No colour. |
| `TT_NO_UPDATE_CHECK=1` | No daily PyPI check. `TT_UPDATE_CHECK_URL` changes the URL. |
| `TT_TELEMETRY_DISABLED=1` | No telemetry at all, and no consent prompt. |
| `TT_TELEMETRY_ENDPOINT`, `TT_TELEMETRY_POSTHOG_KEY`, `TT_TELEMETRY_FLUSH_MODE`, `TT_TELEMETRY_LOG_FILE` | Telemetry settings. |
| `TT_AGENT_MARKETPLACE` | Plugin source for `tt agent`. |
| `TT_STUDIO_HOME` | TT-Studio files. Default `~/.tt-studio`. |
| `TT_DEVICE_ROOT` | Directory that lists the chips. Default `/dev/tenstorrent`. |
| `TT_SERVE_READY_TIMEOUT` | How long `tt serve` waits for the endpoint. |
| `HF_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME` | Hugging Face token and cache. tt reads `HF_TOKEN`, then the token file. |
| `SERVICE_PORT` | Default port for tt-inference-server. A busy `SERVICE_PORT` is an error. |

Variables that tt sets for the tools it runs:

| Tool | Variables |
| --- | --- |
| tt-inference-server `run.py` | `MODEL_SOURCE` (`huggingface` or `noaction`), `HF_TOKEN` (from the login store), `JWT_SECRET` (random; the server runs `--no-auth`), `PYTHONUNBUFFERED=1`, `TT_SERVER_BOOT_ATTEMPTS=1`, `HF_HUB_DISABLE_SHARED_BLOBS=1`. tt keeps a value that you set. |
| tt-model | `HF_HOME` (always), `HF_TOKEN`; for a followed serve also `TT_MODEL_PROGRESS=ndjson`, `TT_MODEL_NO_PIN=1`, `PYTHONUNBUFFERED=1`. |
| tt-studio | `HF_TOKEN`. |
| uv | `UV_TOOL_DIR`, `UV_TOOL_BIN_DIR`. |

## Config keys

`tt config list` shows them all. Defaults:

| Key | Default | Meaning |
| --- | --- | --- |
| `telemetry.enabled` | `false` | Opt-in. tt asks once on the first interactive run. |
| `telemetry.endpoint`, `telemetry.posthog_project_key`, `telemetry.flush_mode` | PostHog US, a public key, `async` | Telemetry transport. |
| `paths.hf_model_cache_directory` | `""` (HF default) | HF cache root (`HF_HOME` meaning). |
| `paths.tt_model_cache_directory` | `""` (cache dir `/models`) | TT-compiled artifacts. |
| `paths.preloaded_volume_directory` | `""` (`~/data/tt-cache`) | Pre-seeded server volumes. |
| `tools.sudo_command` | `"sudo"` | Command for privileged steps. `""` = never use sudo. |
| `tools.override.<tool>` | none | Binary path for a tool. |
| `device.backend` | `"smi"` | Only `smi` exists. |
| `update.check` | `true` | Daily PyPI version check. |
| `output.pager` | `true` | Page long lists. |
| `agent.marketplace_source` | `"tenstorrent/skills"` | Plugin source for `tt agent`. |

## Network access

| Command | Contacts |
| --- | --- |
| Any command (once a day, detached) | PyPI JSON API for `tenstorrent`. Off with `TT_NO_UPDATE_CHECK=1` or `--offline`. |
| Any command (only if telemetry is on) | PostHog. |
| `tt update` | GitHub (golden.json, install.sh), PyPI/uv (tools); install.sh then uses apt/dnf, ppa.tenstorrent.com, GitHub (firmware), Docker. |
| First `tt serve` of a catalog model | GitHub (`git clone tt-inference-server`), PyPI; then the server pulls images (ghcr.io) and weights (Hugging Face). |
| `tt serve ns/name`, `tt model list/search` | Hugging Face Hub (bundles, community catalog). |
