---
name: tt-cli
description: Use the Tenstorrent CLI `tt` (PyPI package `tenstorrent`, 1.3.1) correctly. Use for installing tt (uv, pipx, Nix), the command map, global flags, exit codes, --json and --offline, `tt update` and the golden versions, `tt self tools`, managed tools and TT_TOOL_BIN_* overrides, where tt writes config, caches and logs, and how `tt serve` picks tt-inference-server, TT-Studio or tt-model. Triggers - tt command, tt serve, tt update, tt self, tt config, tt model list/ps/stop/logs, tt launch, tt report, tt agent, tenstorrent CLI, golden versions, exit code 4/5/6/8. For hardware setup (driver, firmware, hugepages) use tt-host-setup. For tt-smi and device health use tt-smi. For bundle serving in depth use tt-model.
---

# tt: the Tenstorrent CLI

`tt` is a thin front end. It does little work itself. It finds or installs other
tools at pinned versions and runs them:

| `tt` command | Tool that does the work |
| --- | --- |
| `tt device ...` | `tt-smi` |
| `tt update` | `uv tool install` (tt-smi, tt-flash, tt-model), `git clone` (tt-inference-server), `install.sh` of tt-installer (driver, hugepages, firmware, docker) |
| `tt serve`, `tt model ...` | tt-inference-server `run.py`, `tt-studio`, or `tt-model` |
| `tt launch ...` | client apps (opencode, aider, Open WebUI, ...) |

The full command tree with every flag is in `references/commands.md`.
Paths, environment variables and config keys are in `references/environment.md`.
The `tt serve` routing is in `references/serve-dispatch.md`.

## Get tt

Native (any Linux, Python 3.10 or later):

```bash
uv tool install tenstorrent==1.3.1     # recommended: tt can then upgrade itself
tt --version                           # prints "tt 1.3.1"
```

`pipx install tenstorrent` also works. Do not install it into a shared venv:
`tt self update` then only prints the command and does not upgrade.

Nix (this repo, no install):

```bash
nix run .#tt-cli -- --help             # tt 1.3.1
nix run .#tt-model -- --help           # the tt-model that tt 1.3.1 pins
```

The Nix `tt` sets `TT_TOOL_BIN_TT_MODEL` to the Nix `tt-model`. So `tt` never
downloads tt-model. It still downloads the other tools (tt-smi, tt-flash,
tt-inference-server, tt-studio) on first use. To keep a Nix host declarative, point
`TT_TOOL_BIN_TT_SMI` at a Nix tt-smi (see `references/environment.md`).

## Rules for agents

1. Add `--json` to every command whose output you parse. Errors then come as one
   JSON object on stdout: `{"error": {"what", "why", "next_step", "exit_code", "code", "reason"}}`.
2. Check the exit code. The codes are a documented contract:

   | Code | Name | Meaning |
   | --- | --- | --- |
   | 0 | OK | Success. Also bare `tt` and bare `tt <group>` (they print help). |
   | 1 | ERROR | Unexpected failure. The traceback goes to a crash log, `-v` prints it. |
   | 2 | USAGE | Bad arguments, or a confirmation is needed and there is no TTY. |
   | 3 | NO_DEVICES | tt-smi ran and reported no devices. |
   | 4 | TOOL_MISSING | A wrapped tool or docker is not installed. |
   | 5 | TOOL_FAILED | A wrapped tool ran and failed. Also: a partial `tt update`. |
   | 6 | NEEDS_SUDO | sudo needs a password and tt cannot prompt. `details.command` has the command to run. |
   | 7 | UNSUPPORTED | Stub command (`tt train`, `tt compile`, `tt model compile`) or unsupported path. |
   | 8 | OFFLINE | Network needed, but `--offline` or no network. |
   | 9 | CONFIG | Bad config key or manifest. |
   | 130 | INTERRUPTED | Ctrl-C. |

3. Use `--dry-run` first. `tt update --dry-run` and `tt serve <model> --dry-run`
   show the plan and the exact command. They do not install anything.
   (`tt update --dry-run` downloads and caches `golden.json` once.)
4. Destructive commands ask for confirmation. Without a TTY, or with `--json`, they
   fail with exit 2 unless you give `--yes`. This applies to `tt update` (when firmware
   can change), `tt device reset`, `tt model rm`, `tt config reset`, unverified bundles in `tt serve`.
   Do not add `--yes` to `tt update` or `tt device reset` without the owner's approval.
5. Set `TT_NO_PAGER=1` (or `--no-pager`) so long lists do not open `less`.
6. In scripts, set `TT_NO_UPDATE_CHECK=1`. Otherwise tt starts a detached process
   once a day that asks PyPI for a newer tt.

## Global flags

Put them before or after the subcommand (`tt --json device status` = `tt device status --json`).

| Flag | Effect |
| --- | --- |
| `--json` | One JSON document on stdout. Never opens a browser or a prompt. |
| `-q`, `--quiet` | Errors only. |
| `-v`, `--verbose` | More detail. Prints the wrapped tool's output and crash tracebacks. |
| `--no-color` | No colour. `NO_COLOR` does the same. |
| `--no-pager` | No pager. |
| `--offline` | Never use the network. Fails with exit 8 and a hint instead. |
| `--version` | Print `tt 1.3.1`. |

## `tt update`: converge the host on the golden versions

tt 1.3.1 pins the tt-sw-manifest release `v4.0.0` and tt-installer `3.6.3`. The golden
versions in `v4.0.0` are:

| Component | Golden |
| --- | --- |
| tt-kmd (driver) | 2.11.0 |
| tt-smi | 6.7.0 |
| tt-flash | 4.1.0 |
| firmware bundle | 19.15.0 |
| hugepages (tenstorrent-tools) | 1.4.1 |
| sfpi | 7.71.0 |
| tt-metal | v0.78.0 |
| tt-inference-server | v0.26.0 (git tag) |
| tt-studio | 2.13.1 |
| tt-model | commit d121c509 |

```bash
tt update --dry-run            # plan: installed vs golden, action per row
tt update                      # do it (asks before a firmware change)
tt update --include-lazy       # also install tt-inference-server and tt-studio now
```

`tt update` runs three phases:

1. **Checks.** It downloads `golden.json` for tag `v4.0.0` and checks its sha256.
2. **Tools.** It installs tt-smi, tt-flash and tt-model with `uv tool install` into
   tt's own data directory. tt-inference-server and tt-studio are "lazy": tt installs
   them on the first `tt serve` that needs them, or with `--include-lazy`.
3. **System.** It downloads tt-installer `install.sh` 3.6.3, checks its sha256 and runs it.
   install.sh calls `sudo` itself. tt runs it with
   `--mode-non-interactive --versions=release --reboot-option=never
   --no-install-inference-server --no-install-studio --no-install-tt-cli
   --use-uv --python-version=3.12 --update-firmware=on`.

See `tt-host-setup` for what install.sh changes on the host. Key facts:

- install.sh supports Ubuntu, Debian, Fedora, RHEL and CentOS only. On NixOS it exits
  with "Unsupported distribution". Do not run `tt update` on a NixOS host. Use the
  `tt-host` NixOS module.
- `--update-firmware=on` flashes a card only if its firmware is older than 19.15.0.
  The flash resets the cards and stops all workloads on them.
- `--force` passes `--update-firmware=force`: it reflashes even current firmware and
  allows downgrades.
- `tt update 3.5.4` runs another tt-installer release. It implies `--force`. tt does
  not check the sha256 of that script. Releases older than 3.0.0 are refused.
- `--offline` skips the System phase. It needs a cached `golden.json`, or
  `TT_GOLDEN_PATH` pointing at one.
- A failed tool does not stop the update. The command then exits 5 and lists it.

Check the result:

```bash
tt self tools --json           # per tool: golden, installed, source, path
tt device status               # needs the driver and tt-smi (see tt-smi skill)
```

`source` in `tt self tools` is one of `env` (a `TT_TOOL_BIN_*` variable),
`override` (config `tools.override.<tool>`), `installed` (tt installed it),
`installer` (found in `~/.tenstorrent-venv/bin`, tt-smi and tt-flash only) or `missing`.

## `tt serve`: which backend runs the model

`tt serve NAME` picks one of three backends:

1. NAME is in the tt-inference-server spec: **tt-inference-server** (`run.py ... --docker-server --no-auth`).
2. NAME is only in TT-Studio's catalog: **TT-Studio** (`tt-studio run NAME`).
3. NAME has the form `namespace/name` and no catalog has it: **tt-model** (a bundle).
4. Anything else: exit 2, "Unknown model".

`--inference-server`, `--studio` or `--model-manager` forces one path. Give at most one.

```bash
tt model list --hw p150 --catalog                      # what runs on this board
tt serve Llama-3.1-8B-Instruct --device p150 --dry-run # plan + exact run.py command
tt serve ns/bundle --dry-run -- --max-model-len 4096   # bundle: args after -- go to tt-model, then vLLM
tt model ps --json                                     # running servers
tt model stop $(tt model ps --names)                   # stop them
```

For a bundle id, tt runs `tt-model --verbose serve ns/bundle --detach [--port N] [args]`
and follows the container log itself. The bundle options (`--profile`, `--detach`,
`--print`, `--refresh`, `--no-weights`, `--yes`) apply only to bundles.
For bundle details, profiles, ports and caches, use the `tt-model` skill.

The serve pitfalls (HF token, ports, chips, docker) are in `references/serve-dispatch.md`.

## Other commands

- `tt config list|get|set|path|sync|reset`: the TOML config. See `references/environment.md`.
- `tt launch <client>`: connect a chat or coding client to a served model.
  `tt launch list` shows the clients. `tt launch disconnect <client>` undoes it.
- `tt report bundle --no-open -o FILE`: a support archive (tt-smi snapshot, config, logs, container logs).
  tt removes secrets from it. It keeps host names and paths. Do not attach it to a public issue.
- `tt report issue --no-browser`: print a prefilled GitHub issue URL.
- `tt agent`: installs Claude Code plugins from `tenstorrent/skills` and starts `claude`.
  It can run the Claude Code installer (`curl ... | bash`). Use `--dry-run` first.

## Things you cannot check without a card

- `tt device ...` output, device indexes and the board-to-`--device` mapping.
- The firmware compare and reset prompt in `tt update`.
- A real `tt serve` boot.
