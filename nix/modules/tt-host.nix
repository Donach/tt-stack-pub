{
  config,
  lib,
  pkgs,
  ...
}:

# NixOS module: a host with Tenstorrent cards (the TT prefill host).
#
# This module does the hardware part only:
#   - the tt-kmd kernel module 2.13.0 (the version production runs),
#     built for config.boot.kernelPackages,
#   - 1 GiB hugepages on the kernel command line and a hugetlbfs mount at
#     /dev/hugepages-1G (the TT user-mode driver needs it for its host buffers),
#   - /dev/tenstorrent/* owned by a group with mode 0660, not the upstream mode 0666,
#   - tt-smi, tt-system-tools and tt-topology,
#   - tenstorrent-inventory.service: a boot check of the card count, the hugepages,
#     the PCIe BAR sizes and the firmware bundle version.
#
# The serving container is in tt-prefill.nix.
#
# tt-flash is not in nixpkgs and this module does not install it. Update the card
# firmware by hand with the vendor tool, never from a unit.

let
  cfg = config.services.tt-stack-pub.tt-host;
  kmd = config.boot.kernelPackages.tt-kmd.overrideAttrs (
    final: prev: {
      version = "2.13.0";
      src = pkgs.fetchFromGitHub {
        owner = "tenstorrent";
        repo = "tt-kmd";
        tag = "ttkmd-${final.version}";
        hash = "sha256-gUJRdpDUZxnKhy8fQ8sTPkF+zGn5ZEHZJaO6qYQTjJE=";
      };
      patches = (prev.patches or [ ]) ++ cfg.kmdPatches;
    }
  );
  pages = cfg.cardCount * cfg.hugepagesPerCard;
  ttSmi = pkgs.callPackage ../tt/tt-smi.nix { };
  inherit (lib) mkEnableOption mkIf mkOption types;
in
{
  options.services.tt-stack-pub.tt-host = {
    enable = mkEnableOption "Tenstorrent card support for the TT prefill host";

    cardCount = mkOption {
      type = types.ints.unsigned;
      default = 2;
      description = ''
        Number of Tenstorrent cards in the host. The published configuration uses
        2 Blackhole P150a cards. The hugepage reservation is cardCount * hugepagesPerCard.
        0 reserves no hugepages and checks no cards.
      '';
    };

    hugepagesPerCard = mkOption {
      type = types.ints.positive;
      default = 2;
      description = ''
        1 GiB hugepages reserved per card. Production uses 2 per card (4 GiB for 2 cards).
        The kernel reserves 1 GiB pages at boot only. They do not go back to the host,
        so do not reserve more than you need.
      '';
    };

    assertCardsPresent = mkOption {
      type = types.bool;
      default = true;
      description = ''
        If true, tenstorrent-inventory.service fails when it finds fewer cards than
        cardCount, or fewer hugepages than requested. Set false to install the host before
        the cards are in it.
      '';
    };

    expectedFirmwareBundle = mkOption {
      type = types.nullOr types.str;
      default = null;
      example = "19.17.2";
      description = ''
        Firmware bundle version that the inventory check expects on each card, as tt-kmd
        shows it in sysfs (tt_fw_bundle_ver). A different version gives a warning in the
        journal, not a failure. null: record the version only.
      '';
    };

    deviceGroup = mkOption {
      type = types.str;
      default = "tenstorrent";
      description = "Group that owns /dev/tenstorrent/*. The device nodes get mode 0660.";
    };

    users = mkOption {
      type = types.listOf types.str;
      default = [ ];
      example = [ "alice" ];
      description = "Users that this module adds to deviceGroup.";
    };

    package.tt-smi = mkOption {
      type = types.package;
      internal = true;
      default = ttSmi;
      defaultText = lib.literalExpression "tt-smi 6.8.2 with its own pyluwen and tt-umd pins (nix/tt/tt-smi.nix)";
      description = "The tt-smi that this module installs. tt-prefill uses it for the card reset.";
    };

    kmdPatches = mkOption {
      type = types.listOf types.path;
      default = [ ];
      description = ''
        Extra patches for tt-kmd. tt-kmd 2.13.0 already frees the scatterlist of a pinned
        buffer by orig_nents (the host memory leak fix that earlier versions needed as a patch).
      '';
    };
  };

  config = mkIf cfg.enable {
    # The same as hardware.tenstorrent.enable in nixpkgs, but with kmdPatches.
    boot.extraModulePackages = [ kmd ];
    boot.kernelModules = [ "tenstorrent" ];
    services.udev.packages = [ kmd ];

    # 1 GiB pages must come from the kernel command line. At run time the kernel
    # usually cannot find enough contiguous memory for them.
    boot.kernelParams = lib.optionals (pages > 0) [
      "hugepagesz=1G"
      "hugepages=${toString pages}"
    ];

    # The same mount as the upstream dev-hugepages\x2d1G.mount. A systemd mount, not a
    # fileSystems entry, so that the NixOS VM test can check it.
    systemd.mounts = lib.optionals (pages > 0) [
      {
        what = "hugetlbfs";
        where = "/dev/hugepages-1G";
        type = "hugetlbfs";
        options = "pagesize=1G,mode=0777";
        wantedBy = [ "multi-user.target" ];
      }
    ];

    users.groups.${cfg.deviceGroup} = { };
    users.users = lib.genAttrs cfg.users (_: {
      extraGroups = [ cfg.deviceGroup ];
    });

    # tt-kmd ships SUBSYSTEM=="tenstorrent", MODE="0666" (every user can open the cards).
    # extraRules come later in the udev order, so this rule wins.
    services.udev.extraRules = ''
      SUBSYSTEM=="tenstorrent", GROUP="${cfg.deviceGroup}", MODE="0660"
    '';

    environment.systemPackages = [
      cfg.package.tt-smi
      (pkgs.tt-system-tools.override { tt-smi = cfg.package.tt-smi; })
      pkgs.tt-topology
      pkgs.pciutils
    ];

    systemd.services.tenstorrent-inventory = {
      description = "Check the Tenstorrent cards and the 1 GiB hugepages";
      wantedBy = [ "multi-user.target" ];
      after = [
        "systemd-udev-settle.service"
        "systemd-modules-load.service"
      ]
      ++ lib.optional (pages > 0) "dev-hugepages\\x2d1G.mount";
      path = [
        pkgs.pciutils
        pkgs.gnugrep
        pkgs.coreutils
      ];
      serviceConfig = {
        Type = "oneshot";
        RemainAfterExit = true;
        StateDirectory = "tenstorrent";
      };
      script = ''
        status=0
        expected=${toString cfg.cardCount}
        want_pages=${toString pages}
        out="$STATE_DIRECTORY/inventory"

        found=$(ls -1 /dev/tenstorrent 2>/dev/null | grep -c '^[0-9]\+$' || true)
        got_pages=$(cat /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages 2>/dev/null || echo 0)
        # The BAR sizes show if the BIOS gave the cards a large 64-bit window
        # (Above 4G decoding). Recorded, not checked.
        bars=$(lspci -d 1e52: -vv 2>/dev/null | grep -o 'size=[0-9]\+[KMG]' | tr '\n' ',' || true)
        fw=""
        for f in /sys/class/tenstorrent/*/tt_fw_bundle_ver; do
          [ -r "$f" ] || continue
          fw="$fw$(cat "$f" 2>/dev/null || echo unreadable),"
        done
        kmd=$(cat /sys/module/tenstorrent/version 2>/dev/null || echo unknown)

        printf 'cards_expected=%s cards_found=%s hugepages_1g_requested=%s hugepages_1g_reserved=%s bar_sizes=%s fw_bundle=%s tt_kmd=%s\n' \
          "$expected" "$found" "$want_pages" "$got_pages" "''${bars:-unknown}" "''${fw:-unknown}" "$kmd" | tee "$out"
        lspci -d 1e52: -vv >> "$out" 2>/dev/null || true

        ${lib.optionalString (cfg.expectedFirmwareBundle != null) ''
          for v in $(echo "$fw" | tr ',' ' '); do
            if [ "$v" != ${lib.escapeShellArg cfg.expectedFirmwareBundle} ]; then
              echo "tenstorrent: WARNING: a card has firmware bundle $v, expected ${cfg.expectedFirmwareBundle}" >&2
            fi
          done
        ''}

        if [ "$expected" -eq 0 ] || [ ${lib.boolToString cfg.assertCardsPresent} != true ]; then
          echo "tenstorrent: card presence is not checked (cardCount=$expected, found $found)" >&2
          exit 0
        fi

        # The hugepage reservation comes from the kernel command line. If the running
        # kernel does not have it, this generation is active but not booted yet. Then the
        # cards and pages cannot be there yet, and a failure here would only roll back a
        # good switch. Report it and exit 0.
        if ! grep -qE '(^| )hugepages=${toString pages}( |$)' /proc/cmdline; then
          echo "tenstorrent: the running kernel has no 'hugepages=$want_pages'. REBOOT to use this configuration. Found $found card(s), $got_pages page(s)." >&2
          echo 'state=reboot-required' >> "$out"
          exit 0
        fi

        if [ "$found" -ne "$expected" ]; then
          echo "tenstorrent: expected $expected card(s), found $found" >&2
          status=1
        fi
        if [ "$got_pages" -lt "$want_pages" ]; then
          echo "tenstorrent: requested $want_pages 1G hugepage(s), the kernel reserved $got_pages (not enough contiguous memory at boot)" >&2
          status=1
        fi
        exit "$status"
      '';
    };
  };
}
