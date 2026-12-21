{
  pkgs,
  lib,
  tt-stack-pub,
}:

# NixOS VM test for services.tt-stack-pub.tt-host.
#
# The VM has no Tenstorrent card. The test checks all that does not need a card:
#   - the kernel reserves the 1 GiB hugepages, and the hugetlbfs mount is at /dev/hugepages-1G,
#   - tt-kmd 2.13.0 is built and installed (modinfo),
#   - the device group, the user in it, and the udev rule with mode 0660,
#   - tt-smi and tt-topology are on PATH,
#   - tenstorrent-inventory.service FAILS: it expects 2 cards and finds none. A pass here
#     would mean that the check does not look at the devices.

pkgs.testers.runNixOSTest {
  name = "tt-stack-pub-tt-host";

  nodes.machine = {
    imports = [ tt-stack-pub.nixosModules.tt-host ];

    services.tt-stack-pub.tt-host = {
      enable = true;
      cardCount = 2;
      hugepagesPerCard = 2;
      users = [ "operator" ];
    };
    users.users.operator.isNormalUser = true;

    # 4 x 1 GiB pages need contiguous memory at boot, with headroom.
    virtualisation.memorySize = 8192;
  };

  testScript = ''
    machine.wait_for_unit("multi-user.target")

    with subtest("1 GiB hugepages are reserved and mounted"):
        machine.succeed("grep -qw 'hugepagesz=1G' /proc/cmdline")
        machine.succeed("grep -qw 'hugepages=4' /proc/cmdline")
        nr = machine.succeed("cat /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages").strip()
        assert nr == "4", f"expected 4 reserved 1G hugepages, got {nr}"
        machine.succeed("mountpoint -q /dev/hugepages-1G")
        machine.succeed("findmnt -no FSTYPE,OPTIONS /dev/hugepages-1G | grep hugetlbfs | grep -q 'pagesize=1024M'")

    with subtest("tt-kmd 2.13.0 is installed"):
        machine.succeed("modinfo tenstorrent")
        version = machine.succeed("modinfo -F version tenstorrent").strip()
        assert version == "2.13.0", f"expected tt-kmd 2.13.0, got {version}"

    with subtest("device group and udev rule"):
        machine.succeed("getent group tenstorrent")
        machine.succeed("id -nG operator | tr ' ' '\\n' | grep -qx tenstorrent")
        machine.succeed(
            "grep -rq 'SUBSYSTEM==\"tenstorrent\", GROUP=\"tenstorrent\", MODE=\"0660\"' /etc/udev/rules.d/"
        )

    with subtest("tools"):
        machine.succeed("tt-smi --help")
        machine.succeed("tt-topology --help")
        machine.succeed("which lspci")

    with subtest("inventory fails without cards and records the state"):
        machine.wait_until_fails("systemctl is-active tenstorrent-inventory.service")
        machine.succeed("journalctl -u tenstorrent-inventory.service | grep -q 'expected 2 card(s), found 0'")
        inv = machine.succeed("cat /var/lib/tenstorrent/inventory")
        assert "hugepages_1g_reserved=4" in inv, inv
        assert "cards_found=0" in inv, inv
  '';
}
