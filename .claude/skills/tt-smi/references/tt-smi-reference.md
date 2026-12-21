# tt-smi reference

From `tt-smi --help` and the source of tt-smi 6.6.0 (the Nix build in this repo).
`tt update` installs 6.7.0. Check `tt-smi -h` on that version for new flags.

## Flags

| Flag | Effect | Changes the card? |
| --- | --- | --- |
| (none) | Interactive TUI. Needs a TTY, else exit 1. | No |
| `-s`, `--snapshot` | Print the JSON snapshot to stdout and exit. | No |
| `-f [FILE]`, `--filename` | Write the snapshot to FILE. No FILE: `~/tt_smi_logs/<date>_results.json`. `-f -` = stdout. | No |
| `--snapshot_no_tty` | Behave as if stdout is not a TTY (plain JSON, UMD logs at error level). | No |
| `-ls`, `--list` | List boards: UMD chip id, PCI BDF, `/dev/tenstorrent/<n>`, board type, series, board number. | No |
| `-c`, `--compact` | TUI without the sidebar. | No |
| `--offline` | TUI does not fetch `golden.json` from GitHub. | No |
| `-l`, `--local` | Local chips only (Wormhole). | No |
| `-v`, `--version` | Print the version. | No |
| `-r [TARGETS...]`, `--reset` | Board reset. TARGETS: UMD ids (`0 1` or `0,1`), PCI BDFs (`0000:0a:00.0`) or `/dev/tenstorrent/N`. None or `all` = every device. One kind per call. | **Yes** |
| `--no_reinit` | After a reset, do not detect the devices again. | with `-r` |
| `--eth_train_skip` | After a reset, do not wait for Ethernet training. | with `-r` |
| `-glx_reset`, `--galaxy_6u_trays_reset` | Reset all ASICs of a Galaxy (uses `sudo ipmitool`). | **Yes** |
| `-glx_reset_auto` | The same, up to 3 tries. | **Yes** |
| `-glx_list_tray_to_device` | Galaxy tray-to-device map. Not in a VM. | No |
| `--use_luwen` | Use the old Luwen driver path instead of UMD. With `-r`, give BDFs or `/dev/tenstorrent/N`, not integers. | No |

Order of checks in `main()`: driver version file, then reset, then Galaxy reset, then
device discovery, then `-ls`, `-s`, `-f`, TUI.

Every command except `--help` and `--version` first reads
`/sys/module/tenstorrent/version`. If the file is missing, tt-smi prints
"No Tenstorrent driver detected!" to stdout and exits 1.

## Snapshot JSON (`tt-smi -s`)

No schema promise from upstream. Top-level keys:

| Key | Content |
| --- | --- |
| `time` | Timestamp. |
| `host_info` | `OS`, `Distro`, `Kernel`, `Hostname`, `Platform`, `Python`, `Memory`, `Driver` (tt-kmd version). |
| `host_sw_vers` | `tt_smi`, `pyluwen`, `tt_umd` versions. |
| `device_info[]` | One entry per chip (a dual-chip board has two). |
| `processes[]` | `pid`, `user`, `device`, `cmdline` of processes that hold a chip. |

Per `device_info[]` entry:

| Key | Fields |
| --- | --- |
| `board_info` | `bus_id`, `board_type` (family plus revision, for example `p300c`; Wormhole adds ` L`/` R`), `board_id`, `coords`, `dram_status`, `dram_speed`, `pcie_speed`, `pcie_width` |
| `telemetry` | `voltage`, `current`, `aiclk`, `power`, `board_power`, `asic_temperature`, `fan_speed`, `heartbeat` |
| `firmwares` | `fw_bundle_version`, `tt_flash_version`, `cm_fw`, `cm_fw_date`, `eth_fw`, `dm_bl_fw`, `dm_app_fw`, `gddr_fw` |
| `limits` | `vdd_min`, `vdd_max`, `tdp_limit`, `tdc_limit`, `asic_fmax`, `therm_trip_l1_limit`, `thm_limit`, `bus_peak_limit`, `fan_rpm_limit`, `board_power_limit` |
| `smbus_telem`, `gddr_telemetry` | Raw telemetry. |

Example queries:

```bash
tt-smi -s | jq -r '.device_info[] | [.board_info.bus_id, .board_info.board_type, .firmwares.fw_bundle_version] | @tsv'
tt-smi -s | jq '.processes'          # who holds the chips
```

## `tt device --json` schema

tt parses the snapshot into a stable shape (fields are `null` when missing, plus a
`warnings` list):

```json
{"host": {"Driver": "...", "...": "..."},
 "devices": [{"index": 0, "board_type": "...", "board_id": "...", "bus_id": "...",
   "coords": "...", "dram_status": "...", "pcie_speed": "...", "pcie_width": "...",
   "voltage_v": 0.0, "current_a": 0.0, "power_w": 0.0, "aiclk_mhz": 0.0,
   "temperature_c": 0.0, "firmware": {"fw_bundle_version": "...", "...": "..."}}],
 "warnings": []}
```

`tt device info` has the same `devices` entries, without `warnings`.

## Files tt-smi writes

| Path | When |
| --- | --- |
| `~/tt_smi_logs/` | `-f` without a file name. |
| the FILE you give | `-f FILE` (parent dirs are created). |

## Network

Only the TUI, without `--offline`: it fetches
`https://github.com/tenstorrent/tt-sw-manifest/releases/latest/download/golden.json`
to show tested versions. `-s`, `-ls` and `-r` do not use the network.
