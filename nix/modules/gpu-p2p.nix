{
  config,
  lib,
  pkgs,
  ...
}:

# NixOS module: GPU peer-to-peer (P2P) over PCIe for the 4x RTX 3080 (GA102) decode host.
#
# Stock GeForce drivers give these cards no peer access, so every GPU-to-GPU copy goes
# through host memory. Two public community changes give real P2P without a vBIOS flash:
#
#   1. ReBAR unlock (github.com/noon-at-cgn/geforce-bar1-resize, MIT). GA102 has a
#      frame-buffer-size override in PCI config dword 0x610. When it is set before the
#      driver binds, the card shows a large Resizable BAR and the kernel resizes BAR1
#      through sysfs. The write is volatile: a power-off sets the card back to its stock
#      256 MiB BAR1. gpu-rebar-arm.service does this at each boot.
#   2. A patched build of the NVIDIA open kernel modules 615.71.09
#      (github.com/noon-at-cgn/geforce-dynbar1-p2p, formerly 3080-20g-p2p) that gives
#      CUDA peer access through dynamic BAR1 windows. It needs BAR1 >= VRAM and
#      RMForceStaticBar1=0 for each card.
#
# This is EXPERIMENTAL: an out-of-tree kernel module patch. Upstream says that it can hang
# the machine or corrupt memory. When this module is off, nothing on the cards changes.
#
# BIOS settings the host needs: "Above 4G Decoding" on, "Resizable BAR" support on, a
# 64-bit prefetchable MMIO window large enough for 4 x 16 GiB, and Secure Boot off (the
# modules are not signed). Upstream tested IOMMU off or in passthrough mode.

let
  cfg = config.services.tt-stack-pub.gpu-p2p;
  kp = config.boot.kernelPackages;

  # The driver version that the P2P patch series is for. The hashes are the NVIDIA
  # downloads for 615.71.09.
  baseDriver = kp.nvidiaPackages.mkDriver {
    version = "615.71.09";
    sha256_64bit = "sha256-zc7tIrvrYSSNGm3qvCWWZz46ZQFpjucayNL9wo87cP4=";
    sha256_aarch64 = "sha256-IbekQhE7cFfmnPZaLY9NDYcF7CoNZ+2Qb7sRd4EOgWM=";
    openSha256 = "sha256-3gByMYIwFzRaLdDG+roCEOuKRRJDrljG9AlLnRZTirM=";
    settingsSha256 = "sha256-LK1LU8mDkM/XVRKPBtuOZh9nIP/lGFLAJnmasEX8jhg=";
    persistencedSha256 = "sha256-qPRb+3d88+2RcpUkoBTbjIaImnQ+jX+/6p1vXcJ5geE=";
  };

  # The fork is a complete 615.71.09 open-gpu-kernel-modules tree. It replaces the open
  # module source; the nixpkgs patches for the stock tree do not apply to it.
  forkSrc = pkgs.fetchFromGitHub {
    inherit (cfg.fork) owner repo rev hash;
  };
  patchedOpen = baseDriver.open.overrideAttrs (_: {
    src = forkSrc;
    patches = [ ];
  });
  p2pDriver = baseDriver.overrideAttrs (old: {
    passthru = old.passthru // {
      open = patchedOpen;
    };
  });

  # Dynamic BAR1 for each card: the full VRAM stays visible to the host under a 16 GiB BAR1.
  perDeviceDwords = lib.concatMapStrings (bdf: "pci=${bdf};RMForceStaticBar1=0;") cfg.bdfs;

  rebarArm = pkgs.writeShellApplication {
    name = "gpu-rebar-arm";
    runtimeInputs = [
      pkgs.pciutils
      pkgs.coreutils
      pkgs.gnused
    ];
    text = ''
      set -uo pipefail
      N=${toString cfg.rebarN}                 # BAR1 size is 64 MiB << N
      MASK=$((0x0f80))                         # bits 11:7 (keep the GEN2/GEN3 bits)
      FIELD=$((0x800 | (N << 7)))              # FB_SIZE_OVERRIDE_EN + value N
      SET=$(printf '%08x:%08x' "$FIELD" "$MASK")
      CAP_BIT=$((N + 10))                      # bit in 0xbbc for 64 MiB << N
      IDX=$((N + 6))                           # resource1_resize size index
      BYTES=$((64 << (N + 20)))

      arm_one() {
        local bdf=$1 dev=/sys/bus/pci/devices/$1
        [ -e "$dev" ] || { echo "$bdf absent, skip"; return; }
        local id; id="$(cat "$dev/vendor"):$(cat "$dev/device")"; id=''${id//0x/}
        [ "$id" = "${cfg.deviceId}" ] || { echo "$bdf is $id, not ${cfg.deviceId}, skip"; return; }
        if [ -e "$dev/driver" ]; then echo "$bdf already has a driver, skip"; return; fi
        local cur; cur=$(setpci -s "$bdf" 0x610.L 2>/dev/null) || { echo "$bdf 0x610 unreadable"; return; }
        if [ $((0x$cur & MASK)) != "$FIELD" ]; then
          setpci -s "$bdf" "0x610.L=$SET" || { echo "$bdf 0x610 write failed"; return; }
        fi
        if [ $((0x$(setpci -s "$bdf" 0x610.L) & MASK)) != "$FIELD" ]; then
          echo "$bdf 0x610 did not latch"; return
        fi
        if [ $(((0x$(setpci -s "$bdf" 0xbbc.L) >> CAP_BIT) & 1)) != 1 ]; then
          echo "$bdf capability did not get wider, skip resize"; return
        fi
        local start end _
        read -r start end _ < <(sed -n 2p "$dev/resource" 2>/dev/null) || start=""
        if [ -n "$start" ] && [ $((end - start + 1)) = "$BYTES" ]; then
          echo "$bdf already armed and resized"; return
        fi
        local rmask; rmask=$(cat "$dev/resource1_resize" 2>/dev/null) || rmask=0
        if [ $(((0x$rmask >> IDX) & 1)) != 1 ]; then
          echo "$bdf resize mask did not get wider ($rmask), skip"; return
        fi
        if echo "$IDX" >"$dev/resource1_resize" 2>/dev/null; then
          echo "$bdf armed and resized to $((64 << N)) MiB"
        else
          echo "$bdf armed but the resize failed; BAR1 keeps its size"
        fi
      }

      for bdf in ${lib.concatStringsSep " " cfg.bdfs}; do arm_one "$bdf"; done

      # A new card or NIC can move a GPU to a new address. That GPU then keeps its stock
      # BAR1 and gets no P2P. Say so in the journal.
      listed=" ${lib.concatStringsSep " " cfg.bdfs} "
      for dev in /sys/bus/pci/devices/*; do
        id="$(cat "$dev/vendor"):$(cat "$dev/device")"; id=''${id//0x/}
        bdf=''${dev##*/}
        if [ "$id" = "${cfg.deviceId}" ] && [ "''${listed#* "$bdf" }" = "$listed" ]; then
          echo "WARNING: $bdf is a ${cfg.deviceId} but is not in services.tt-stack-pub.gpu-p2p.bdfs: not armed, no P2P"
        fi
      done
    '';
  };
in
{
  options.services.tt-stack-pub.gpu-p2p = {
    enable = lib.mkEnableOption "experimental GPU P2P for RTX 3080 cards (ReBAR unlock + patched NVIDIA 615.71.09 open modules)";

    bdfs = lib.mkOption {
      type = lib.types.listOf (lib.types.strMatching "[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\\.[0-7]");
      example = [
        "0000:01:00.0"
        "0000:41:00.0"
        "0000:82:00.0"
        "0000:c1:00.0"
      ];
      description = ''
        Full PCI addresses of the GA102 cards (see `lspci -D -d 10de:2206`). The unit arms
        and enables P2P only on these. It logs every other GA102 card it finds.
      '';
    };

    rebarN = lib.mkOption {
      type = lib.types.ints.between 0 13;
      default = 8;
      description = ''
        BAR1 size exponent: BAR1 is 64 MiB << N. N = 8 gives 16 GiB, the smallest size that
        covers 10 GB of VRAM. Each card needs that much 64-bit MMIO space under its bridge.
      '';
    };

    deviceId = lib.mkOption {
      type = lib.types.str;
      default = "10de:2206";
      description = "vendor:device that the arm script changes (GA102 RTX 3080). It skips all other ids.";
    };

    powerLimitWatts = lib.mkOption {
      type = lib.types.nullOr lib.types.ints.positive;
      default = 160;
      description = ''
        Power limit for each GPU in watts, set at boot (null: stock limit). Four RTX 3080
        cards make power spikes at the same time during a P2P all-reduce. Without a cap, a
        card can lose power and drop off the bus (Xid 79). Production: 160 W default.
      '';
    };

    powerLimitOverridesWatts = lib.mkOption {
      type = lib.types.attrsOf lib.types.ints.positive;
      default = { };
      example = {
        "0000:01:00.0" = 175;
        "0000:41:00.0" = 165;
        "0000:82:00.0" = 180;
        "0000:c1:00.0" = 175;
      };
      description = ''
        Power limits by PCI address, set after powerLimitWatts. Production uses 165 to 180 W
        per card to balance the sustained clocks of four Gen4 x16 cards.
      '';
    };

    fork = {
      owner = lib.mkOption {
        type = lib.types.str;
        default = "noon-at-cgn";
        description = "GitHub owner of the patched open kernel modules.";
      };
      repo = lib.mkOption {
        type = lib.types.str;
        default = "geforce-dynbar1-p2p";
        description = "GitHub repository of the patched open kernel modules.";
      };
      rev = lib.mkOption {
        type = lib.types.str;
        default = "cbb4fce1b4e75158b7923d076a147d1f19e9fce3";
        description = "Pinned commit (the one production runs).";
      };
      hash = lib.mkOption {
        type = lib.types.str;
        default = "sha256-0HMBHC14uPn0AtsfhhmTwsfzS7+dqmpVNXfJeIbdQfs=";
        description = "SRI hash of the pinned source.";
      };
    };
  };

  config = lib.mkIf cfg.enable {
    assertions = [
      {
        assertion = cfg.bdfs != [ ];
        message = "services.tt-stack-pub.gpu-p2p.bdfs must list the PCI addresses of the RTX 3080 cards.";
      }
    ];

    services.xserver.videoDrivers = [ "nvidia" ];
    hardware.graphics.enable = lib.mkDefault true;
    hardware.nvidia = {
      package = p2pDriver;
      open = true;
      # Do not let nvidia-drm take the cards at early boot before the arm runs.
      # A headless compute host does not need modesetting.
      modesetting.enable = false;
      nvidiaSettings = false;
    };

    # Arm the BAR before any kernel module loads: the resize works only while no driver
    # has the device.
    systemd.services.gpu-rebar-arm = {
      description = "Arm the GA102 BAR1 size override before the GPU driver binds";
      wantedBy = [ "sysinit.target" ];
      before = [ "systemd-modules-load.service" ];
      after = [ "systemd-journald.socket" ];
      unitConfig.DefaultDependencies = false;
      serviceConfig = {
        Type = "oneshot";
        RemainAfterExit = true;
        TimeoutStartSec = 60;
        ExecStart = lib.getExe rebarArm;
      };
    };

    # Cap GPU power after the driver loads. Persistence mode keeps the limit when no
    # process has the GPU open. Never fatal.
    systemd.services.gpu-power-cap =
      lib.mkIf (cfg.powerLimitWatts != null || cfg.powerLimitOverridesWatts != { })
        {
          description = "Cap GA102 GPU power (stability under P2P all-reduce)";
          wantedBy = [ "multi-user.target" ];
          after = [
            "systemd-modules-load.service"
            "nvidia-persistenced.service"
          ];
          serviceConfig = {
            Type = "oneshot";
            RemainAfterExit = true;
            ExecStart = pkgs.writeShellScript "gpu-power-cap" ''
              set -uo pipefail
              smi=${p2pDriver.bin}/bin/nvidia-smi
              "$smi" -pm 1 || echo "persistence mode failed (continuing)"
              ${lib.optionalString (cfg.powerLimitWatts != null) ''
                "$smi" -pl ${toString cfg.powerLimitWatts} || echo "default power limit failed"
              ''}
              ${lib.concatStringsSep "\n" (
                lib.mapAttrsToList (address: watts: ''
                  "$smi" -i ${lib.escapeShellArg address} -pl ${toString watts} ||
                    echo "power limit failed for "${lib.escapeShellArg address}
                '') cfg.powerLimitOverridesWatts
              )}
            '';
          };
        };

    # Dynamic BAR1 for each listed card, stock ReBAR detection off (gpu-rebar-arm sets the
    # BAR size), UVM HMM off.
    boot.extraModprobeConfig = ''
      options nvidia NVreg_RegistryDwordsPerDevice="${perDeviceDwords}" NVreg_EnableResizableBar=0
      options nvidia_uvm uvm_disable_hmm=1
    '';

    # The cards are on different PCIe root complexes, so `nvidia-smi topo -m` shows SYS.
    # NCCL uses P2P only up to NCCL_P2P_LEVEL, so it must be SYS. A service unit does not
    # inherit this session variable: the decode unit sets it in its own environment.
    environment.sessionVariables.NCCL_P2P_LEVEL = "SYS";
  };
}
