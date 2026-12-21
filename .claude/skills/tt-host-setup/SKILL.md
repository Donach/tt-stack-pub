---
name: tt-host-setup
description: Prepare and check a host with Tenstorrent cards - the tt-kmd kernel driver, 1 GiB hugepages, card firmware (tt-flash), device permissions and docker - natively with `tt update` / tt-installer, or declaratively with this repo's `tt-host` NixOS module. Use before the first `tt serve`, after a kernel or firmware change, or when tt-smi says "No Tenstorrent driver detected", hugepages are missing, firmware is old, or a container reports "No chips detected". Triggers - tt-kmd, tenstorrent-dkms, hugepages, /dev/hugepages-1G, firmware, fw_bundle_version, tt-flash, tt update, tt-installer, install.sh, tt-host module, tenstorrent-inventory, /dev/tenstorrent permissions, tt-topology. For device status and resets use tt-smi. For the tt CLI itself use tt-cli.
---

# Tenstorrent host setup

A TT host needs five things. Check them in this order:

| # | Item | Check command (read-only) | Good result |
| --- | --- | --- | --- |
| 1 | Cards on PCIe | `lspci -d 1e52:` | One line per chip |
| 2 | Driver tt-kmd | `cat /sys/module/tenstorrent/version` | `2.11.0` (golden for tt 1.3.1, and this repo) |
| 3 | Device nodes | `ls -l /dev/tenstorrent/` | One node per chip, your user can read and write it |
| 4 | 1 GiB hugepages | `cat /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages` and `findmnt /dev/hugepages-1G` | At least 2 per card; mount present |
| 5 | Firmware | `cat /sys/class/tenstorrent/*/tt_fw_bundle_ver` or `tt device info --json` | The version you expect (see below) |

Also needed to serve: docker (or podman for tt-inference-server only) that your user
can run without sudo, and Python 3.10+ for `tt`.

Then run `tt-smi -s` (see the `tt-smi` skill). If it lists every chip, the host is ready.

Firmware versions:

| Source | Version |
| --- | --- |
| Golden for tt 1.3.1 (`tt update` flashes up to this) | 19.15.0 |
| This repo's production run | the version in `docs/deploy.md` (read it; it changes) |

## Choose a path

| Host | Use | Do not use |
| --- | --- | --- |
| NixOS | The `tt-host` module of this flake (`nixosModules.tt-host`) | `tt update`: install.sh exits "Unsupported distribution" on NixOS |
| Ubuntu, Debian, Fedora, RHEL, CentOS | `tt update` (it runs tt-installer) | Manual driver builds, unless you need this repo's tt-kmd patch |

Every step below changes the host. Most need root, and some reset the cards.
Get the owner's approval first. Never run them on a host that serves traffic.

## Path A: NixOS with the `tt-host` module

```nix
# flake inputs: tt-stack-pub.url = "github:Donach/tt-stack-pub";
imports = [ tt-stack-pub.nixosModules.tt-host ];
services.tt-stack-pub.tt-host = {
  enable = true;
  cardCount = 2;                     # number of cards
  hugepagesPerCard = 2;              # 1 GiB pages per card; 2 x 2 = 4 here
  expectedFirmwareBundle = "19.14.0";# value of tt_fw_bundle_ver on a good card; null = record only
  users = [ "alice" ];               # added to group "tenstorrent"
};
```

Then `nixos-rebuild switch --flake .#<host>` and **reboot**. The hugepages come from
the kernel command line, so they exist only after a reboot.

What the module does (details in `references/nixos-tt-host.md`):

- tt-kmd from `boot.kernelPackages` with this repo's patch (`patches/tt-kmd/`; it fixes a
  host memory leak behind an IOMMU).
- `hugepagesz=1G hugepages=<cardCount*hugepagesPerCard>` and a hugetlbfs mount at `/dev/hugepages-1G`.
- `/dev/tenstorrent/*` group `tenstorrent`, mode 0660 (upstream is 0666).
- Installs tt-smi (6.6.0, patched build), tt-system-tools, tt-topology, pciutils.
- `tenstorrent-inventory.service`: checks card count, hugepages, BAR sizes, firmware, driver at boot.
- It does **not** install tt-flash or docker.

Verify:

```bash
systemctl status tenstorrent-inventory      # fails if cards or pages are missing
cat /var/lib/tenstorrent/inventory          # cards_found, hugepages_1g_reserved, fw_bundle, tt_kmd
journalctl -u tenstorrent-inventory -b      # "REBOOT to use this configuration" = not rebooted yet
```

## Path B: native, with `tt update`

```bash
uv tool install tenstorrent==1.3.1
tt update --dry-run                 # read the plan first
tt update                           # asks before a firmware flash; install.sh asks for sudo
sudo reboot                         # tt runs install.sh with --reboot-option=never
tt device status                    # after the reboot
```

What `tt update` changes (tt-installer 3.6.3, `--versions=release`):

- Adds the Tenstorrent package repository (`ppa.tenstorrent.com`) and installs
  `tenstorrent-dkms` (tt-kmd, DKMS), `tenstorrent-tools` (hugepages setup), `sfpi`
  through apt or dnf, with base packages (git, dkms, rust, pipx, jq, ...).
- Installs docker if no container runtime is present, and adds your user to the
  `docker` group. Log out and in again after that.
- Installs tt-smi and tt-flash into `~/.tenstorrent-venv` (and tt-smi 6.7.0, tt-flash 4.1.0
  into tt's own data dir).
- Writes a `tt-metalium` wrapper script into `~/.local/bin` (image pulled on first use).
- Downloads the firmware bundle from GitHub and runs `tt-flash flash <bundle>`.
  With `--update-firmware=on`, tt-flash flashes only chips with older firmware.
  A flash ends with a card reset.
- tt answers the firmware prompt only with `--yes`. Without a TTY and without `--yes`
  it stops with exit 2 before anything changes.

Flags that change the risk:

| Flag | Effect |
| --- | --- |
| `--force` | Reflash even current firmware; allow downgrades. |
| `tt update 3.x.y` | Another installer release, unpinned, implies `--force`. |
| `--offline` | Tools only. The system stack is skipped. |

Before `tt update` on a production host, compare the card firmware (`tt-smi -s`) with the version in `docs/deploy.md`.
`tt update` flashes every card older than 19.15.0. With `--force` it also flashes newer cards back to 19.15.0.
If the production firmware is older than 19.15.0, do not run `tt update` on that host.

## Firmware only: tt-flash

Firmware is the riskiest step. Read `references/tt-flash.md` first. Short form:

```bash
tt device info --json | jq -r '.devices[].firmware.fw_bundle_version'   # current
tt-flash --version                                                       # 4.1.0
tt-flash flash fw_pack-19.15.0.fwbundle                                  # flash a local bundle
```

- tt-flash is not in nixpkgs and this repo does not package it. Use the copy that
  `tt update` installs, or `uvx --from tt-flash==4.1.0 tt-flash ...`.
- Stop every workload on the cards first. The flash ends with a reset (`--no-reset` skips it).
- Do not interrupt it. tt-flash ignores Ctrl-C during the write.

## Device permissions

`tt serve` runs containers as your uid and primary gid only (`--user uid:gid`).

- Upstream tt-kmd: mode 0666. Every user can open the cards.
- This repo's `tt-host` module: mode 0660, group `tenstorrent`. A bundle container then
  sees "No chips detected" unless your **primary** group is `tenstorrent`. Supplementary
  group membership is not enough inside the container.

## tt-topology

`tt-topology` writes Ethernet coordinates into Wormhole boards (n150/n300) that are
cabled together. It is not for Blackhole (p150/p300). `tt-topology -ls` only lists.
Any other mode writes to the cards: do not run it without the owner.

## Not verified here (needs real cards)

- That `tt update` and tt-installer 3.6.3 converge a real host. The flags and steps
  above come from the source of tt 1.3.1 and install.sh 3.6.3.
- tt-flash 4.1.0 on NixOS (it uses prebuilt `pyluwen` wheels).
- Whether the firmware compare in `tt update` reads `fw_bundle_version` correctly on P150/P300.
