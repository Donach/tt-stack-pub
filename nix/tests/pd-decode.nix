{
  pkgs,
  lib,
  tt-stack-pub,
}:

# Check of the decode host modules without GPUs and without the large builds.
#
# 1. Evaluate a NixOS system with pd-decode and pd-link, then compare the
#    generated units with configs/ (argv, environment, connector JSON, unit
#    order, firewall rules). The unit strings are taken out of their
#    derivation context, so the check does not build the driver, the venv or
#    the CUDA kernels.
# 2. Evaluate the same system without draftVocabFile and check that the
#    assertion fails with its message.
# 3. Build the small packages (pd-split, draft-vocab-public) and start the
#    router's --help with its real interpreter (all router imports resolve).
let
  system = "x86_64-linux";
  src = tt-stack-pub.outPath or tt-stack-pub;
  pkgsSet = tt-stack-pub.packages.${system};

  host =
    extra:
    import (pkgs.path + "/nixos/lib/eval-config.nix") {
      inherit system;
      modules = [
        tt-stack-pub.nixosModules.pd-decode
        tt-stack-pub.nixosModules.pd-link
        {
          nixpkgs.pkgs = pkgs;
          system.stateVersion = "26.05";
          boot.loader.grub.enable = false;
          fileSystems."/" = {
            device = "/dev/null";
            fsType = "ext4";
          };
          services.xserver.videoDrivers = [ "nvidia" ];
          hardware.nvidia.open = false;

          services.tt-stack-pub.pd-decode = {
            enable = true;
            ttHost = "192.0.2.1";
            decodeAddress = "192.0.2.2";
          };
          services.tt-stack-pub.pd-link = {
            enable = true;
            interface = "eth1";
            peerAddress = "192.0.2.1";
          };
        }
        extra
      ];
    };

  good = host {
    services.tt-stack-pub.pd-decode.draftVocabFile = "${pkgsSet.draft-vocab-public}/thinkingcap-freq-rank.npy";
  };
  missingVocab = host { };

  c = good.config;
  svc = c.systemd.services;
  plain = s: builtins.unsafeDiscardStringContext (toString s);
  failed = a: map (x: x.message) (lib.filter (x: !x.assertion) a);

  facts = {
    decode = {
      execStart = plain svc.pd-rtx-decode.serviceConfig.ExecStart;
      environment = lib.mapAttrs (_: plain) svc.pd-rtx-decode.environment;
      after = svc.pd-rtx-decode.after;
      wants = svc.pd-rtx-decode.wants;
      requires = svc.pd-rtx-decode.requires;
      expectBanners = c.services.tt-stack-pub.pd-decode.decode.expectBanners;
    };
    broker = {
      execStart = plain svc.pd-handoff-broker.serviceConfig.ExecStart;
      pythonpath = plain svc.pd-handoff-broker.environment.PYTHONPATH;
      before = svc.pd-handoff-broker.before;
    };
    router = {
      execStart = plain svc.pd-router.serviceConfig.ExecStart;
      pythonpath = plain svc.pd-router.environment.PYTHONPATH;
      after = svc.pd-router.after;
      listen = c.systemd.sockets.pd-router.socketConfig.ListenStream;
    };
    # Kept with its context: the check reads this small script.
    weightsScript = toString svc.pd-decode-weights.serviceConfig.ExecStart;
    firewall = c.networking.firewall.extraCommands;
    sysctl = lib.mapAttrs (_: toString) (
      lib.filterAttrs (n: _: lib.hasPrefix "net." n) c.boot.kernel.sysctl
    );
    nixLd = c.programs.nix-ld.enable;
    goodFailedAssertions = failed c.assertions;
    missingVocabFailedAssertions = failed missingVocab.config.assertions;
    paths = {
      pdSplit = plain c.services.tt-stack-pub.pd-decode.pdSplit;
      rtxopt = plain c.services.tt-stack-pub.pd-decode.rtxopt;
      stateDir = c.services.tt-stack-pub.pd-decode.stateDir;
      draftVocab = plain c.services.tt-stack-pub.pd-decode.draftVocabFile;
    };
  };
  factsFile = pkgs.writeText "pd-decode-facts.json" (builtins.toJSON facts);
in
pkgs.runCommand "pd-decode-check"
  {
    nativeBuildInputs = [ pkgs.python3 ];
    configs = "${src}/configs";
    pdSplit = pkgsSet.pd-split;
    draftVocab = pkgsSet.draft-vocab-public;
    routerPython = pkgsSet.pd-router-python;
  }
  ''
    # The real router interpreter imports every router module.
    HOME=$TMPDIR PYTHONPATH=$pdSplit/router $routerPython/bin/python3 $pdSplit/router/router.py --help > router-help.txt
    grep -q -- --handoff-target router-help.txt

    python3 ${./pd-decode-check.py} ${factsFile} $configs > check.log || { cat check.log; exit 1; }
    cat check.log
    cp check.log $out
  ''
