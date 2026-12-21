# Example decode host: 4x NVIDIA RTX 3080 10 GB with GPU P2P, the RTX decode server,
# the broker and the router.
#
# Replace the values marked CHANGE, add your hardware-configuration.nix, then:
#   nixos-rebuild switch --flake .#example-decode-host
# The first switch needs a reboot (new NVIDIA driver, BAR arm before the driver loads).
#
# Before the first boot (BIOS):
#   - "Above 4G Decoding" on and "Resizable BAR" support on. Each card needs a 16 GiB BAR1,
#     so the 64-bit prefetchable MMIO window must hold 4 x 16 GiB.
#   - Secure Boot off: the patched NVIDIA modules are not signed.
#   - Upstream of the P2P patch tested IOMMU off or in passthrough mode (iommu=pt).
#   - RAM: 188 GiB or more.
{
  lib,
  tt-stack-pub,
  ...
}:
{
  imports = [
    tt-stack-pub.nixosModules.gpu-p2p
    tt-stack-pub.nixosModules.pd-decode
    tt-stack-pub.nixosModules.pd-link
  ];

  # ---- CHANGE: your hardware (replace with your hardware-configuration.nix) ----
  networking.hostName = "rtx-decode";
  fileSystems."/" = {
    device = "/dev/disk/by-label/nixos";
    fsType = "ext4";
  };
  boot.loader.systemd-boot.enable = true;
  boot.loader.efi.canTouchEfiVariables = true;
  system.stateVersion = "26.05";
  nixpkgs.config.allowUnfree = true; # the NVIDIA userspace driver is unfree

  # ---- GPU P2P (experimental; see nix/modules/gpu-p2p.nix) ----
  services.tt-stack-pub.gpu-p2p = {
    enable = true;
    # CHANGE: the PCI addresses of your four cards: `lspci -D -d 10de:2206`.
    bdfs = [
      "0000:01:00.0"
      "0000:41:00.0"
      "0000:82:00.0"
      "0000:c1:00.0"
    ];
    powerLimitWatts = 160; # production default
    # Production sets 165 to 180 W per card. Tune per card for your cooling and power supply.
    # powerLimitOverridesWatts = { "0000:01:00.0" = 175; "0000:41:00.0" = 165; "0000:82:00.0" = 180; "0000:c1:00.0" = 175; };
  };

  # ---- decode server, broker and router ----
  # The options and their meaning are in nix/modules/pd-decode.nix.
  services.tt-stack-pub.pd-decode = {
    enable = true;
    ttHost = "10.0.0.1"; # CHANGE: TT host address on the direct link
    decodeAddress = "10.0.0.2"; # CHANGE: this host on the direct link (= decodeHost of tt-prefill)
    draftVocabFile = "${tt-stack-pub.packages.x86_64-linux.draft-vocab-public}/thinkingcap-freq-rank.npy";
  };

  # The direct link to the TT host: the broker port opens for the TT address only,
  # socket buffers go up. The options are in nix/modules/pd-link.nix.
  services.tt-stack-pub.pd-link = {
    enable = true;
    interface = "enp129s0"; # CHANGE: the interface that faces the TT host
    peerAddress = "10.0.0.1"; # CHANGE: = ttHost
    address = "10.0.0.2"; # CHANGE: = decodeAddress (null: set the address elsewhere)
    prefixLength = 30;
    # The broker, and the router for the TT host's drain hold (POST /router/tt-hold on a planned TT stop).
    allowedTCPPorts = [
      18731
      8790
    ];
  };

  services.openssh.enable = lib.mkDefault true;
}
