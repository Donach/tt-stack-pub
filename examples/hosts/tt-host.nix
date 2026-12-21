# Example TT prefill host: 2x Tenstorrent Blackhole P150a, one QSFP-DD cable between the cards.
#
# Replace the values marked CHANGE, add your hardware-configuration.nix, then:
#   nixos-rebuild switch --flake .#example-tt-host
# The first switch needs a reboot: the hugepages come from the kernel command line.
#
# Before the first boot:
#   - BIOS: "Above 4G Decoding" on (the cards need large 64-bit BARs).
#   - Card firmware: production runs firmware bundle 19.17.2 (see expectedFirmwareBundle).
#     Update it with the vendor tool tt-flash, by hand, before you install this host.
#   - RAM: 94 GiB or more (the container limit is 76 GiB, plus 4 GiB of hugepages).
#   - Disk: about 60 GB for the checkpoints and caches under stateDir.
{
  lib,
  tt-stack-pub,
  ...
}:
{
  imports = [
    tt-stack-pub.nixosModules.tt-host
    tt-stack-pub.nixosModules.tt-prefill
  ];

  # ---- CHANGE: your hardware (replace with your hardware-configuration.nix) ----
  networking.hostName = "tt-prefill";
  fileSystems."/" = {
    device = "/dev/disk/by-label/nixos";
    fsType = "ext4";
  };
  boot.loader.systemd-boot.enable = true;
  boot.loader.efi.canTouchEfiVariables = true;
  system.stateVersion = "26.05";

  # ---- cards, driver, hugepages ----
  services.tt-stack-pub.tt-host = {
    enable = true;
    cardCount = 2;
    hugepagesPerCard = 2; # 4 GiB of 1 GiB hugepages, as in production
    expectedFirmwareBundle = null; # CHANGE: set the version that `cat /sys/class/tenstorrent/*/tt_fw_bundle_ver` shows on a good card
    users = [ ]; # CHANGE: operator accounts that may open the cards
  };

  # ---- the prefill server ----
  services.tt-stack-pub.tt-prefill = {
    enable = true;
    decodeHost = "10.0.0.2"; # CHANGE: decode host address on the direct link
    port = 8000;
    stateDir = "/var/lib/tt-stack-pub";

    # The image: "registry" pulls ghcr.io/donach/vllm-tt:k2-mr-pk3r-serve.
    # "nix" builds it from source with tt-image/ (about 2 hours, 120 GB of disk).
    image.source = "registry";

    # Drain through the router before a planned stop. The router port must be open for this
    # host on the direct link (decode-host.nix, pd-link.allowedTCPPorts).
    routerHold.url = "http://10.0.0.2:8790"; # CHANGE: decode host address on the direct link
    # image.source = "nix";
    # image.package = tt-stack-pub.packages.x86_64-linux.tt-image;

    # The checkpoint is gated on Hugging Face. Accept the terms on the model page,
    # create a read token and put it in this file (mode 0400, owner root). Keep it out of git.
    huggingface.tokenFile = "/var/lib/tt-stack-pub/secrets/hf-token"; # CHANGE
  };

  # Optional: keep the Docker image store on the same disk as the models.
  # virtualisation.docker.daemon.settings.data-root = "/var/lib/tt-stack-pub/docker";

  # The direct link to the decode host. CHANGE the interface name and addresses.
  # networking.interfaces.enp65s0.ipv4.addresses = [ { address = "10.0.0.1"; prefixLength = 30; } ];

  services.openssh.enable = lib.mkDefault true;
}
