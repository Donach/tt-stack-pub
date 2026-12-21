---
name: tt-smi
description: Check and reset Tenstorrent cards with tt-smi and `tt device` (status, info, reset, top). Use to list cards, read temperature, power, clock, DRAM and firmware versions, take a JSON snapshot, find which /dev/tenstorrent chip is which, or reset a card safely. Triggers - tt-smi, tt-smi -s, tt-smi -ls, tt-smi -r, tt device status, tt device info, tt device reset, tt device top, tt smi, board reset, card health, "No Tenstorrent driver detected", "No chips detected", fw_bundle_version, snapshot JSON. For driver, firmware and hugepages install use tt-host-setup.
---

# tt-smi and `tt device`

`tt device` is a wrapper. Every `tt device` command runs `tt-smi`.

| You want | `tt` command | Direct tt-smi |
| --- | --- | --- |
| Board, temperature, power, clock, DRAM | `tt device status --json` | `tt-smi -s` |
| PCIe, board id, firmware versions | `tt device info --json [INDEX...]` | `tt-smi -s` |
| tt-smi's own JSON | `tt device status --raw` | `tt-smi -s` |
| List boards and /dev/tenstorrent ids | none | `tt-smi -ls` |
| Reset cards | `tt device reset [INDEX...] --yes` | `tt-smi -r [TARGETS]` |
| Interactive TUI | `tt device top` (or `tt smi`) | `tt-smi` |

The tt-smi flags and the snapshot fields are in `references/tt-smi-reference.md`.

## Get tt-smi

- Nix (this repo): the `tt-host` NixOS module installs it (nixpkgs tt-smi 6.6.0 with a
  tt-umd build fix, `nix/tt/tt-smi.nix`). To run it without the module:
  `nix build --impure --expr 'let f = builtins.getFlake (toString ./.); p = import f.inputs.nixpkgs { system = "x86_64-linux"; }; in p.callPackage ./nix/tt/tt-smi.nix {}'`.
  The plain nixpkgs `tt-smi` does not build at this nixpkgs pin.
- Native: `tt update` installs tt-smi 6.7.0 into tt's data dir. tt-installer puts it in
  `~/.tenstorrent-venv/bin/tt-smi`. Without either: `uv tool install tt-smi==6.7.0`.
- To make `tt device` use a given binary: `export TT_TOOL_BIN_TT_SMI=/path/to/tt-smi`.

## Read-only checks (safe at any time)

```bash
tt-smi --version                    # 6.6.0 (Nix) or 6.7.0 (tt update)
cat /sys/module/tenstorrent/version # driver version; tt-smi reads this file first
ls /dev/tenstorrent/                # one node per chip: 0, 1, ...
tt-smi -ls                          # boards, PCI BDF, /dev/tenstorrent/<n>, board type
tt-smi -s > snapshot.json           # full JSON snapshot on stdout
tt device status --json             # the same, parsed into a stable schema
tt device info --json               # firmware: devices[].firmware.fw_bundle_version
```

Use `tt-smi -s` for scripts. Do not use `-f` without a file name: tt-smi then writes
to `~/tt_smi_logs/<date>_results.json` (the help text says `~/tt_smi/`; the code
uses `~/tt_smi_logs/`). `-s` wins over `-f` when you give both.

## Failure messages and exit codes

| Symptom | Cause | Next step |
| --- | --- | --- |
| tt-smi: "No Tenstorrent driver detected!" exit 1 | `/sys/module/tenstorrent/version` is missing: tt-kmd is not loaded | `tt-host-setup` skill |
| tt-smi: "No Tenstorrent devices detected!" exit 1 | Driver loaded, no chip found | Check `lspci -d 1e52:`, card seating, BIOS "Above 4G decoding" |
| tt-smi: "Error in detecting devices!" exit 1 | UMD could not open the chips | Permission on `/dev/tenstorrent/*`, or another process holds them |
| tt-smi: "No TTY detected!" exit 1 | `tt-smi` with no flag in a pipe | Use `tt-smi -s` |
| `tt device status`: exit 5, "tt-smi exited with status 1" | Any tt-smi failure above. tt-smi prints to stdout, so tt shows no reason. | Run `tt-smi -s` yourself to see the message |
| `tt device status`: exit 3 | tt-smi worked but listed no devices | as above |
| `tt device status`: exit 4 | tt-smi not found | `tt update`, or set `TT_TOOL_BIN_TT_SMI` |
| In a container: "No chips detected" | The uid or gid in the container cannot open `/dev/tenstorrent/*` | Device mode 0666, or the user's primary group owns the nodes |

## Reset a card

A reset stops every process that uses the cards. A served model dies. Other users'
jobs die. Do this only with the owner's approval.

1. Find out who holds the cards:
   ```bash
   cat /proc/driver/tenstorrent/*/pids     # host processes with the chips open
   tt model ps --json                      # model servers started by tt
   docker ps                               # other containers
   ```
2. Stop those users first (`tt model stop <name>`, `systemctl stop tt-prefill` on this repo's host).
3. Reset:
   ```bash
   tt device reset --yes          # all cards: runs `sudo tt-smi -r`
   tt device reset 0 1 --yes      # runs `sudo tt-smi -r 0,1`
   tt-smi -r                      # direct; all devices
   tt-smi -r 0000:0a:00.0         # direct; by PCI BDF (see tt-smi -ls)
   ```
4. Verify: `tt-smi -s` lists all chips again. Wait for Ethernet training on multi-chip
   boards (tt-smi waits by default; `--eth_train_skip` skips it).

Rules:

- `tt device reset` always runs tt-smi through `sudo` (config `tools.sudo_command`).
  If sudo needs a password and there is no TTY, tt exits 6 and prints the command.
  Do not work around it. Give the command to the owner.
- Without `--yes` and without a TTY, `tt device reset` exits 2.
- tt-smi itself does not call sudo for a card reset. It needs write access to the
  device nodes. (Galaxy tray resets call `sudo ipmitool`.)
- `tt device reset` indexes are positions in the snapshot list. tt-smi `-r` integers are
  UMD logical ids. They are expected to match, but this was not checked on hardware.
  When in doubt, reset by PCI BDF with tt-smi directly.
- Do not mix target kinds in one `tt-smi -r` (ids, BDFs, `/dev/tenstorrent/N`).

On this repo's TT host, `tt-prefill.service` resets the cards itself, and only when
no process or other container holds them (`nix/modules/tt-prefill.nix`). Prefer
`systemctl restart tt-prefill` over a manual reset there.

## The TUI

`tt device top` replaces the tt process with `tt-smi`. It needs a TTY. The TUI asks
GitHub for the newest `golden.json` to show "Tested Versions". Use `tt-smi --offline`
on hosts without network.

## Not verified here (needs a card)

- Snapshot content on real cards, index order, P300 dual-chip listing.
- Reset behaviour and timing, and whether a reset needs root with mode 0660 nodes.
