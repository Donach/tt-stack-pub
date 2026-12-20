{
  pkgs,
  lib,
  tt-stack-pub,
}:

# NixOS VM test for services.tt-stack-pub.tt-prefill.
#
# The VM has no card, no image and no network. The test replaces the docker CLI with
# nix/tt/fake-docker.py and runs the real unit chain:
#   tt-prefill-image (pull + layer check) -> hold guard -> stop old -> card probe ->
#   image check -> docker run -> readiness (completion, banners, served checkpoint).
# It then checks the rendered docker run argv against configs/, and that the unit refuses:
#   - a server whose boot log misses a banner,
#   - an image whose layers are not the pinned layers.

let
  fakeDocker = pkgs.writeShellScriptBin "docker" ''
    export FAKE_DOCKER_PINS=${tt-stack-pub}/tt-image/pins.json
    export FAKE_DOCKER_BANNERS=${tt-stack-pub}/nix/tt/expected-banners.json
    exec ${pkgs.python3}/bin/python3 -I ${tt-stack-pub}/nix/tt/fake-docker.py "$@"
  '';
  # virtualisation.docker wants a package with dockerd; this one only sleeps.
  fakeDockerPkg = pkgs.symlinkJoin {
    name = "fake-docker";
    paths = [
      fakeDocker
      (pkgs.writeShellScriptBin "dockerd" "exec sleep infinity")
    ];
    meta.mainProgram = "docker";
  };
in
pkgs.testers.runNixOSTest {
  name = "tt-stack-pub-tt-prefill";

  nodes.machine = {
    imports = [
      tt-stack-pub.nixosModules.tt-host
      tt-stack-pub.nixosModules.tt-prefill
    ];

    services.tt-stack-pub.tt-host = {
      enable = true;
      cardCount = 2;
      hugepagesPerCard = 1;
      assertCardsPresent = false; # no cards in the VM
    };

    services.tt-stack-pub.tt-prefill = {
      enable = true;
      decodeHost = "10.0.0.2";
      huggingface.fetch = false; # no network in the VM
      image.source = "registry";
      startTimeoutSec = 120;
      coldStartTimeoutSec = 120;
    };

    virtualisation.docker.package = fakeDockerPkg;
    systemd.services.docker.serviceConfig.Type = lib.mkForce "simple";
    environment.systemPackages = [ pkgs.jq ];
    virtualisation.memorySize = 4096;
  };

  testScript =
    { nodes, ... }:
    ''
    import json
    nodes_firewall_ports = ${builtins.toJSON nodes.machine.networking.firewall.allowedTCPPorts}

    machine.wait_for_unit("multi-user.target")

    with subtest("units are ordered and require their dependencies"):
        unit = machine.succeed("systemctl cat tt-prefill.service")
        requires = machine.succeed("systemctl show -p Requires --value tt-prefill.service").split()
        after = machine.succeed("systemctl show -p After --value tt-prefill.service").split()
        for dep in ["docker.service", "tenstorrent-inventory.service", "tt-prefill-image.service"]:
            assert dep in requires and dep in after, (dep, requires, after)
        assert "Restart=on-failure" in unit
        assert "RestartSec=30s" in unit
        assert "StartLimitBurst=3" in unit
        assert "StartLimitIntervalSec=1800" in unit
        assert "ExecCondition=" in unit
        assert "ExecStop=" in unit and "stop -t 60 tt-prefill" in unit
        machine.succeed("systemctl list-timers | grep -q tt-prefill-watchdog")
        machine.fail("systemctl cat tt-prefill-weights.service")

    with subtest("the server starts and passes readiness"):
        machine.wait_for_unit("tt-prefill.service", timeout=600)
        machine.succeed("systemctl is-active tt-prefill-image.service")
        machine.wait_until_succeeds("journalctl -u tt-prefill.service | grep -q 'runs the published configuration'", timeout=120)
        machine.succeed("journalctl -u tt-prefill.service | grep -q 'banners verified'")
        machine.succeed("journalctl -u tt-prefill.service | grep -q 'mesh opened OK'")
        machine.succeed("journalctl -u tt-prefill-image.service | grep -q 'has the pinned layers'")
        assert machine.succeed("cat /run/tt-prefill/start").strip() == "cold"

    with subtest("docker run argv equals configs/ with the placeholders filled"):
        argv = json.loads(machine.succeed("cat /var/lib/fake-docker/run-argv.json"))
        envs = [argv[i + 1] for i, a in enumerate(argv) if a == "-e"]
        tmpl = [l.strip() for l in open("${tt-stack-pub}/configs/tt-serving.env") if l.strip() and not l.startswith("#")]
        assert len(envs) == len(tmpl), (len(envs), len(tmpl))
        assert not any("''${" in e for e in envs), [e for e in envs if "''${" in e]
        assert "QWEN36_PD_EXPORT_TARGET_ALLOW=10.0.0.2:18731" in envs
        assert "QWEN36_PREFIX_MAX_SNAPSHOTS=auto" in envs
        model = "/var/lib/tt-stack-pub/models/ThinkingCap-Qwen3.8-27B-bfp4-GPTQ-tt"
        assert f"HF_MODEL={model}" in envs
        assert f"QWEN36_MTP_BATCH_WEIGHTS={model}" in envs
        img = argv.index("ghcr.io/donach/vllm-tt:k2-mr-pk3r-serve")
        assert argv[img + 1 : img + 4] == ["python3", "-m", "vllm.entrypoints.openai.api_server"]
        args = json.load(open("${tt-stack-pub}/configs/tt-serving.args.json"))
        args = [a.replace("''${MODEL_DIR}", model).replace("''${TT_PORT}", "8000") for a in args]
        assert argv[img + 4 :] == args, argv[img + 4 :]
        for flag in ["--network host", "--shm-size 2g", "--cap-add CAP_SYS_NICE", "--stop-timeout 60",
                     "--memory 76g", "--log-driver json-file", "--device /dev/tenstorrent/0",
                     "--device /dev/tenstorrent/1", "-v /dev/hugepages-1G:/dev/hugepages-1G"]:
            assert flag in " ".join(argv[:img]), flag
        # The published image has the serving files in it: no file mounts.
        mounts = [argv[i + 1] for i, a in enumerate(argv[:img]) if a == "-v"]
        assert all(m.split(":")[0] in ("/dev/hugepages-1G",) or m.startswith("/var/lib/tt-stack-pub/") for m in mounts), mounts
        assert len(mounts) == 4, mounts

    with subtest("hugepage mount and firewall"):
        machine.succeed("mountpoint -q /dev/hugepages-1G")
        assert 8000 in nodes_firewall_ports, nodes_firewall_ports

    with subtest("a server with a missing banner is refused"):
        machine.succeed("touch /var/lib/fake-docker/drop-banner")
        machine.execute("systemctl restart tt-prefill.service")
        machine.wait_until_succeeds("journalctl -u tt-prefill.service | grep -q 'REFUSING the server'", timeout=300)
        machine.succeed("journalctl -u tt-prefill.service | grep -q 'missing banner'")
        machine.succeed("rm /var/lib/fake-docker/drop-banner")
        machine.succeed("systemctl stop tt-prefill.service; systemctl reset-failed tt-prefill.service")

    with subtest("an image with other layers is refused"):
        machine.succeed("touch /var/lib/fake-docker/bad-layers")
        machine.fail("systemctl restart tt-prefill-image.service")
        machine.succeed("journalctl -u tt-prefill-image.service | grep -q 'does not have the 22 pinned layers'")
        machine.succeed("rm /var/lib/fake-docker/bad-layers")

    with subtest("the server starts again; the second start is warm"):
        machine.succeed("mkdir -p /var/lib/tt-stack-pub/tt-cache/thinkingcap-bfp4-g2-1x2/x")
        machine.succeed("systemctl restart tt-prefill-image.service")
        machine.succeed("systemctl start tt-prefill.service")
        machine.wait_for_unit("tt-prefill.service", timeout=300)
        assert machine.succeed("cat /run/tt-prefill/start").strip() == "warm"
        machine.succeed("systemctl stop tt-prefill.service")
        calls = machine.succeed("cat /var/lib/fake-docker/calls.log")
        assert '["stop", "-t", "60", "tt-prefill"]' in calls, calls[-2000:]
  '';
}
