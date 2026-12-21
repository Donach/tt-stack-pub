# tt-flash 4.1.0 reference

From `tt-flash --help` and the source of tt-flash 4.1.0 (PyPI). tt-flash is the golden
version for tt 1.3.1. It writes card firmware. Every `flash` run can make a card
unusable if it fails. Get the owner's approval.

## Get it

| Way | Command |
| --- | --- |
| `tt update` | Installs it into tt's data dir: `tt self tools` shows the path. |
| tt-installer | `~/.tenstorrent-venv/bin/tt-flash` |
| uv, one-off | `uvx --from tt-flash==4.1.0 tt-flash --help` |
| Nix | Not packaged (not in nixpkgs, not in this repo). |

## Commands

```text
tt-flash [-v] [--no-color] [--no-tty] {flash,verify} ...
```

### `tt-flash flash [FWBUNDLE]`

| Flag | Effect |
| --- | --- |
| `FWBUNDLE` | Path to a `.fwbundle` file (a tar with `manifest.json`). |
| `-d [VERSION]`, `--download [VERSION]` | Download `fw_pack-<v>.fwbundle` from GitHub `tenstorrent/tt-system-firmware`. No VERSION = latest release. Cached in `~/.cache/tt-flash/`. |
| `--skip-missing-fw` | Continue if the bundle has no firmware for a detected board. |
| `--force` | Skip the version and board checks. Does not rewrite boot images. |
| `--update-boot-images` | Also write bootloader and recovery images. Default: leave them, so a power loss cannot break the boot path. |
| `--allow-major-downgrades` | Allow a major version downgrade. |
| `--no-reset` | Do not reset the cards at the end. The new firmware then runs only after a reset or power cycle. |
| `--fw-tar FILE` | Deprecated name for the bundle path. |

What `flash` does, in order (stages SETUP, DETECT, FLASH):

1. Open the bundle and read its version.
2. Detect local chips (Ethernet ignored).
3. For a P300 with a missing or misconfigured chip: stop, unless `--force` (then the
   incomplete P300 is skipped).
4. Verify the package, then flash all chips in parallel. Ctrl-C is ignored while it writes.
5. If all chips succeeded and no `--no-reset`: reset the cards and run a post-flash check.
6. Print `FLASH SUCCESS` (exit 0) or `FLASH FAILED` (exit is the sum of per-chip return codes, or 1).

Without `--force`, tt-flash refuses a downgrade or a board mismatch. `tt update`
runs it via install.sh as `tt-flash flash <bundle>`, or with `--force` under
`tt update --force`.

### `tt-flash verify`

The help says it checks the SPI contents. In 4.1.0 `main()` has no handler for it:
it prints "Error: No handler for command verify." and exits 1. Do not rely on it.
Read the running version with `tt-smi -s` (`firmwares.fw_bundle_version`) or
`/sys/class/tenstorrent/*/tt_fw_bundle_ver` instead.

## Privileges

tt-flash does not call sudo. It needs read and write access to `/dev/tenstorrent/*`.
On this repo's NixOS hosts that means the `tenstorrent` group.
install.sh runs it as the normal user.

## Before and after

```bash
# before
cat /proc/driver/tenstorrent/*/pids           # must be empty
tt model ps --json                            # no servers
tt-smi -s | jq -r '.device_info[].firmwares.fw_bundle_version'

# after
tt-smi -s | jq -r '.device_info[].firmwares.fw_bundle_version'
```

## Network

`-d` calls the GitHub API and downloads the asset. A local bundle path needs no network.
