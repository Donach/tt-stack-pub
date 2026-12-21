# The `tt-host` NixOS module (this repo)

Source: `nix/modules/tt-host.nix`. Example host: `examples/hosts/tt-host.nix`.
VM test: `nix/tests/tt-host.nix`.

## Options (`services.tt-stack-pub.tt-host.*`)

| Option | Default | Meaning |
| --- | --- | --- |
| `enable` | `false` | Turn the module on. |
| `cardCount` | `2` | Cards in the host. 0 = reserve no pages, check no cards. |
| `hugepagesPerCard` | `2` | 1 GiB pages per card. The kernel reserves them at boot and does not give them back. |
| `assertCardsPresent` | `true` | Inventory unit fails on too few cards or pages. Set `false` to install before the cards are in. |
| `expectedFirmwareBundle` | `null` | Expected `tt_fw_bundle_ver`. A mismatch is a journal warning, not a failure. |
| `deviceGroup` | `"tenstorrent"` | Group of `/dev/tenstorrent/*` (mode 0660). |
| `users` | `[]` | Users added to `deviceGroup`. |
| `kmdPatches` | this repo's sg_helpers patch | Patches for tt-kmd. `[]` = stock nixpkgs tt-kmd. |
| `package.tt-smi` (internal) | `nix/tt/tt-smi.nix` | The tt-smi it installs. `tt-prefill` uses it for resets. |

## What it sets

| Setting | Value |
| --- | --- |
| `boot.extraModulePackages`, `boot.kernelModules` | patched tt-kmd 2.11.0, module `tenstorrent` |
| `services.udev.packages` | tt-kmd udev rules |
| `services.udev.extraRules` | `SUBSYSTEM=="tenstorrent", GROUP="<deviceGroup>", MODE="0660"` |
| `boot.kernelParams` | `hugepagesz=1G hugepages=<cardCount*hugepagesPerCard>` |
| `systemd.mounts` | hugetlbfs at `/dev/hugepages-1G`, `pagesize=1G,mode=0777` |
| `environment.systemPackages` | tt-smi 6.6.0 (tt-umd build fix), tt-system-tools 1.4.1, tt-topology 1.2.20, pciutils |
| `systemd.services.tenstorrent-inventory` | oneshot at boot, writes `/var/lib/tenstorrent/inventory` |

The pinned nixpkgs `tt-system-tools` does not build with the plain nixpkgs `tt-smi`.
The module passes the fixed tt-smi to it. Do the same if you use these packages elsewhere.
The nixpkgs `tt-system-tools` package contains only `tt-oops` (a diagnostics collector).
It does not set up hugepages: the module does that.

## The inventory unit

It records:

```text
cards_expected=2 cards_found=2 hugepages_1g_requested=4 hugepages_1g_reserved=4 bar_sizes=... fw_bundle=19.14.0, tt_kmd=2.11.0
```

plus `lspci -d 1e52: -vv`. It reads `/dev/tenstorrent`, `/sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages`,
`/sys/class/tenstorrent/*/tt_fw_bundle_ver` and `/sys/module/tenstorrent/version`.

Results:

| Journal line | Meaning | Exit |
| --- | --- | --- |
| `the running kernel has no 'hugepages=N'. REBOOT ...` | New config active, not booted yet. State `reboot-required`. | 0 |
| `expected N card(s), found M` | Card missing, or driver did not bind. | 1 |
| `requested N 1G hugepage(s), the kernel reserved M` | Not enough contiguous memory at boot. | 1 |
| `WARNING: a card has firmware bundle X, expected Y` | Firmware differs from `expectedFirmwareBundle`. | 0 |
| `card presence is not checked` | `cardCount = 0` or `assertCardsPresent = false`. | 0 |

## Using `tt` on a NixOS host

- Get `tt` from the flake: `nix run .#tt-cli -- ...` (it already uses the Nix tt-model).
- Point tt at the module's tt-smi so it does not download its own:
  `export TT_TOOL_BIN_TT_SMI=/run/current-system/sw/bin/tt-smi`
  or `tt config set tools.override.tt-smi /run/current-system/sw/bin/tt-smi`.
- Do not run `tt update`. Its tool phase downloads tt-smi and tt-flash, and its system
  phase (install.sh) fails on NixOS. Change versions in Nix instead.
- tt-flash is not provided. Flash firmware by hand, before the host is in service.
