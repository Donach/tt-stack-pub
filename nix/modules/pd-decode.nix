{
  config,
  lib,
  pkgs,
  ...
}:

# NixOS module: the RTX decode host of the P/D split.
#
# Three services, started in this order:
#   pd-handoff-broker  receives the KV/state handoffs from the TT host (TCP,
#                      default port 18731) into a memfd arena that the decode
#                      TP workers share (abstract Unix socket @pd-handoff).
#   pd-rtx-decode      vLLM 0.32.0, TP=4 on four RTX 3080, with rtxopt and the
#                      TT handoff KV connector (default port 8765).
#   pd-router          the public OpenAI-compatible endpoint in front of TT
#                      prefill and RTX decode (socket-activated, default 8790).
# One more unit, pd-decode-weights, downloads the decode checkpoint (a public
# Hugging Face repository at a pinned revision) before the decode and the
# router start.
#
# Single source of truth: the env values, argv and connector configuration
# come from configs/ of this repository (rtx-decode.env, rtx-decode.args.json,
# kv-transfer-config.json, broker.env, router.args.json, manifest.json). This
# module reads those files and fills in the ${...} placeholders from its
# options. It does not repeat the values.
#
# This module does not configure the NVIDIA driver. Enable a driver that
# supports CUDA 13 (hardware.nvidia), and for the PCIe-IPC all-reduce a
# driver with peer-to-peer support between the four cards (see the gpu-p2p
# module).

with lib;

let
  cfg = config.services.tt-stack-pub.pd-decode;

  repo = cfg.source;
  defaultPackages = import ../pkgs {
    inherit pkgs lib;
    src = repo;
  };

  # --- configs/ -------------------------------------------------------------

  # A KEY=VALUE env file: comments and blank lines are skipped, one pair of
  # surrounding double quotes is removed.
  parseEnv =
    file:
    let
      lines = splitString "\n" (builtins.readFile file);
      pair =
        l:
        let
          m = builtins.match "([A-Za-z_][A-Za-z0-9_]*)=(.*)" l;
          v = elemAt m 1;
          q = builtins.match "\"(.*)\"" v;
        in
        if m == null then null else nameValuePair (elemAt m 0) (if q == null then v else elemAt q 0);
    in
    listToAttrs (filter (x: x != null) (map pair lines));

  decodeEnvFile = parseEnv (repo + "/configs/rtx-decode.env");
  brokerEnvFile = parseEnv (repo + "/configs/broker.env");
  manifest = importJSON (repo + "/configs/manifest.json");
  checkpoint = manifest.model.measured_rtx_checkpoint;

  # ${NAME} placeholders that configs/ uses, and their values.
  placeholders = {
    PD_ROOT = cfg.stateDir;
    TT_HOST = cfg.ttHost;
    DECODE_HOST = cfg.decodeAddress;
    RTX_PORT = toString cfg.decode.port;
    ROUTER_PORT = toString cfg.router.port;
    PD_BROKER_PORT = toString cfg.broker.port;
    DRAFT_VOCAB_FILE = toString cfg.draftVocabFile;
  };
  subst =
    s:
    let
      r = replaceStrings (map (k: "\${${k}}") (attrNames placeholders)) (attrValues placeholders) s;
    in
    if hasInfix "\${" r then throw "pd-decode: unknown placeholder in configs/ value: ${s}" else r;
  substDeep =
    v:
    if isString v then
      subst v
    else if isList v then
      map substDeep v
    else if isAttrs v then
      mapAttrs (_: substDeep) v
    else
      v;

  expectBanners = splitString "," decodeEnvFile.EXPECT_BANNERS;

  # The process environment of the decode: rtx-decode.env without
  # EXPECT_BANNERS (a readiness setting, not a vLLM setting). The two file
  # paths point into the Nix store and to the draft vocabulary option.
  decodeEnvFromConfigs =
    mapAttrs (_: subst) (removeAttrs decodeEnvFile [ "EXPECT_BANNERS" ])
    // {
      RTXOPT_DRAFT_VOCAB_FILE = toString cfg.draftVocabFile;
      RTXOPT_AR_Q8_SO = "${cfg.rtxopt}/fi_ipc_rtx/prebuilt/pcie_ipc_comm_rtx_bw80_v3.so";
    };

  decodeArgs = substDeep (importJSON (repo + "/configs/rtx-decode.args.json"));
  kvTransferConfig = substDeep (importJSON (repo + "/configs/kv-transfer-config.json"));
  routerArgs = substDeep (importJSON (repo + "/configs/router.args.json"));

  # --- runtime pieces -------------------------------------------------------

  venv = cfg.vllmEnv;
  pdSplit = cfg.pdSplit;
  xxhash312 = "${pkgs.python312Packages.xxhash}/${pkgs.python312.sitePackages}";
  driver = config.hardware.nvidia.package;
  cu13 = "${venv}/${venv.cu13}";

  # libcuda.so for Triton and for the FlashInfer JIT links, from the system driver.
  libshim = pkgs.runCommand "pd-libcuda-shim" { } ''
    mkdir -p $out
    ln -s ${driver}/lib/libcuda.so.1 $out/libcuda.so
    ln -s ${driver}/lib/libcuda.so.1 $out/libcuda.so.1
  '';

  # CUDA_HOME for the JIT builds at run time (FlashInfer, Triton): the CUDA 13
  # tree of the venv's nvidia wheels. FlashInfer links its ops with
  # -L$CUDA_HOME/lib64{,/stubs} -lcudart -lcuda, and the wheel lib directory has
  # only versioned names, so lib64 adds libcudart.so and stubs/libcuda.so.
  cudaHome = pkgs.runCommand "pd-cuda-home" { } ''
    mkdir -p $out/lib64/stubs
    ln -s ${cu13}/bin $out/bin
    ln -s ${cu13}/include $out/include
    for f in ${cu13}/lib/*; do ln -s "$f" $out/lib64/; done
    ln -s libcudart.so.13 $out/lib64/libcudart.so
    ln -s ${driver}/lib/libcuda.so $out/lib64/stubs/libcuda.so
  '';

  d = cfg.stateDir;
  results = "${d}/results";
  hfHome = "${d}/hf";
  modelDir =
    if cfg.modelDir != null then
      cfg.modelDir
    else
      "${hfHome}/hub/models--${replaceStrings [ "/" ] [ "--" ] cfg.decodeModel.repo}/snapshots/${cfg.decodeModel.revision}";
  fetchWeights = cfg.modelDir == null;

  path = concatStringsSep ":" [
    "${venv}/bin"
    "${cu13}/bin"
    "${pkgs.gcc}/bin"
    "${pkgs.coreutils}/bin"
    "/run/wrappers/bin"
    "/run/current-system/sw/bin"
  ];

  baseEnv = {
    PATH = mkForce path;
    LD_LIBRARY_PATH = "${libshim}:${pkgs.stdenv.cc.cc.lib}/lib:${driver}/lib";
    TRITON_LIBCUDA_PATH = "${libshim}";
    CUDA_HOME = "${cudaHome}";
    CC = "${pkgs.gcc}/bin/gcc";
    CXX = "${pkgs.gcc}/bin/g++";
    TRITON_CC = "${pkgs.gcc}/bin/gcc";
    # The pip nvcc is 13.4, the pip CUDA runtime headers are 13.0.
    NVCC_APPEND_FLAGS = "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK";
    # The wheel executables (nvcc, ptxas, ninja) run through nix-ld.
    NIX_LD = "/run/current-system/sw/share/nix-ld/lib/ld.so";
    NIX_LD_LIBRARY_PATH = "/run/current-system/sw/share/nix-ld/lib";
    TMPDIR = "${d}/tmp";
    XDG_CACHE_HOME = "${d}/xdg";
    HF_HOME = hfHome;
    HF_HUB_DISABLE_PROGRESS_BARS = "1";
    HF_HUB_DISABLE_TELEMETRY = "1";
    VLLM_CACHE_ROOT = "${d}/vllmcache";
    TORCHINDUCTOR_CACHE_DIR = "${d}/inductor";
    TRITON_CACHE_DIR = "${d}/triton";
    FLASHINFER_WORKSPACE_BASE = "${d}/fi";
    PYTHONUNBUFFERED = "1";
  };

  stateSubdirs = [
    "results"
    "tmp"
    "xdg"
    "hf"
    "vllmcache"
    "inductor"
    "triton"
    "fi"
  ];

  log = "${results}/serve-${cfg.decode.label}.log";

  # Fail the start unless vLLM answers /v1/models and every expected rtxopt
  # banner is in this start's part of the log. A /health 200 alone is not
  # enough: a lever that did not engage changes speed and numerics.
  readiness = pkgs.writeShellScript "pd-rtx-decode-ready" ''
    set -u
    PATH=${
      makeBinPath [
        pkgs.coreutils
        pkgs.curl
        pkgs.gnugrep
        pkgs.systemd
      ]
    }
    off=$(cat /run/pd-rtx-decode/log-offset 2>/dev/null || echo 0)
    deadline=$((SECONDS + ${toString cfg.decode.readyTimeoutSec}))
    until curl -fsS -m 5 http://127.0.0.1:${toString cfg.decode.port}/v1/models >/dev/null 2>&1; do
      if [ "$(systemctl show -p MainPID --value pd-rtx-decode.service)" = 0 ]; then
        echo "pd-rtx-decode: vLLM stopped during startup; end of ${log}:" >&2
        tail -c +$((off + 1)) ${log} | tail -n 40 >&2
        exit 1
      fi
      [ $SECONDS -lt $deadline ] || { echo "pd-rtx-decode: not ready after ${toString cfg.decode.readyTimeoutSec} s" >&2; exit 1; }
      sleep 3
    done
    missing=
    for b in ${escapeShellArgs cfg.decode.expectBanners}; do
      tail -c +$((off + 1)) ${log} | grep -q "$b[= ].*engaged\|$b engaged" || missing="$missing $b"
    done
    if [ -n "$missing" ]; then echo "pd-rtx-decode: banners missing:$missing" >&2; exit 1; fi
    echo "pd-rtx-decode: ready, banners: ${concatStringsSep " " cfg.decode.expectBanners}"
  '';

  # The draft vocabulary needs its .json sidecar (special ids); without it
  # every TP worker stops at boot.
  draftVocabCheck = pkgs.writeShellScript "pd-draft-vocab-check" ''
    f=${escapeShellArg (toString cfg.draftVocabFile)}
    [ -f "$f" ] || { echo "pd-rtx-decode: draftVocabFile $f does not exist" >&2; exit 1; }
    [ -f "''${f%.npy}.json" ] || { echo "pd-rtx-decode: $f has no ''${f%.npy}.json sidecar" >&2; exit 1; }
  '';

  weightsFetch = pkgs.writeShellScript "pd-decode-weights" ''
    set -eu
    PATH=${
      makeBinPath [
        pkgs.coreutils
        pkgs.python3Packages.huggingface-hub
      ]
    }
    done=${escapeShellArg "${hfHome}/.pd-decode-weights-${cfg.decodeModel.revision}.done"}
    if [ -f "$done" ] && [ -f ${escapeShellArg "${modelDir}/config.json"} ]; then
      echo "pd-decode-weights: ${cfg.decodeModel.repo}@${cfg.decodeModel.revision} is present"
      exit 0
    fi
    hf download ${escapeShellArg cfg.decodeModel.repo} --revision ${escapeShellArg cfg.decodeModel.revision}
    [ -f ${escapeShellArg "${modelDir}/config.json"} ] || {
      echo "pd-decode-weights: download finished, but ${modelDir} has no config.json" >&2
      exit 1
    }
    touch "$done"
  '';

  isDefaultUser = cfg.user == "pd-decode";
in
{
  options.services.tt-stack-pub.pd-decode = {
    enable = mkEnableOption "the RTX decode host of the P/D split (handoff broker, decode vLLM, router)";

    source = mkOption {
      type = types.path;
      default = ../..;
      defaultText = literalExpression "<this repository>";
      description = "Repository tree that holds configs/, pd/ and rtx/.";
    };

    user = mkOption {
      type = types.str;
      default = "pd-decode";
      description = "Account of all services. It owns `stateDir`. The module creates the default account.";
    };

    group = mkOption {
      type = types.str;
      default = "pd-decode";
      description = "Group of `user`.";
    };

    stateDir = mkOption {
      type = types.str;
      default = "/var/lib/pd-decode";
      description = ''
        Weights (hf/), JIT and compile caches (vllmcache, inductor, triton, fi, xdg, tmp)
        and results/ (logs). Needs about 20 GB for the weights and some GB for caches.
      '';
    };

    ttHost = mkOption {
      type = types.str;
      example = "192.0.2.1";
      description = ''
        IP address of the TT prefill host. The router sends prefill to http://<ttHost>:8000 and the
        KV connector accepts fill requests from TT ports 8000 and 8001. The router also accepts
        POST /router/tt-hold from this address (--tt-hold-allow). It compares the request's peer IP
        address with this string, so give an IP address, not a host name.
      '';
    };

    decodeAddress = mkOption {
      type = types.str;
      example = "192.0.2.2";
      description = ''
        Address of this host that the TT host sends handoffs to (on the interconnect, if you have one).
        The router gives `<decodeAddress>:<broker.port>` to TT as the handoff target.
      '';
    };

    decodeModel = {
      repo = mkOption {
        type = types.str;
        default = checkpoint.repo;
        description = "Hugging Face repository of the decode checkpoint (public, no token needed).";
      };
      revision = mkOption {
        type = types.str;
        default = checkpoint.revision;
        description = "Pinned commit of `decodeModel.repo`. The TT side must use the same checkpoint and template.";
      };
    };

    modelDir = mkOption {
      type = types.nullOr types.str;
      default = null;
      description = ''
        Use this local snapshot directory instead of the download. When null (the default),
        pd-decode-weights downloads `decodeModel` into `stateDir`/hf.
      '';
    };

    draftVocabFile = mkOption {
      # A string, not a Nix path: a path literal would copy the .npy into the
      # store without its .json sidecar.
      type = types.nullOr types.str;
      default = null;
      example = literalExpression ''"''${tt-stack-pub.packages.x86_64-linux.draft-vocab-public}/thinkingcap-freq-rank.npy"'';
      description = ''
        Draft vocabulary ranking for RTXOPT_DRAFT_VOCAB_FILE: an int32 .npy with at least 65536
        token ids and a .json sidecar with the same stem. Required.
        Production used a ranking mixed with counts from its own traffic, which is not published.
        The package draft-vocab-public is the public-corpus ranking. The draft vocabulary does not
        change the output (the target model verifies every draft); it changes the acceptance rate.
      '';
    };

    nativeKernels = mkOption {
      type = types.enum [
        "source"
        "prebuilt"
      ];
      default = "source";
      description = ''
        Where the native sm_86 kernels of rtxopt come from.
        source: built by Nix from rtx/rtxopt with nvcc 13.4.92 (package rtxopt).
        prebuilt: the production binaries, checked against the sha256 in
        nix/pkgs/rtxopt/prebuilt.json (package rtxopt-prebuilt). The repository does not include
        them; add your copies to the Nix store first.
      '';
    };

    vllmEnv = mkOption {
      type = types.package;
      default = defaultPackages.vllm-env;
      defaultText = literalExpression "tt-stack-pub vllm-env";
      description = "Python 3.12 venv with vLLM 0.32.0 (CUDA 13), from the wheels pinned in nix/pkgs/vllm-env/wheels.json.";
    };

    pdSplit = mkOption {
      type = types.package;
      default = defaultPackages.pd-split;
      defaultText = literalExpression "tt-stack-pub pd-split";
      description = "Router, broker, connector and prompt guard code in the production layout.";
    };

    rtxopt = mkOption {
      type = types.package;
      default = if cfg.nativeKernels == "source" then defaultPackages.rtxopt else defaultPackages.rtxopt-prebuilt;
      defaultText = literalExpression "rtxopt or rtxopt-prebuilt, from nativeKernels";
      description = "The rtxopt directory (first on the decode PYTHONPATH).";
    };

    broker = {
      port = mkOption {
        type = types.port;
        default = toInt brokerEnvFile.PD_BROKER_PORT;
        description = "TCP port of the handoff receiver. Open it to the TT host only (see the pd-link module).";
      };
      arenaMiB = mkOption {
        type = types.ints.positive;
        default = toInt brokerEnvFile.PD_ARENA_MB;
        description = "Size of the memfd arena for received handoffs (from configs/broker.env).";
      };
    };

    decode = {
      port = mkOption {
        type = types.port;
        default = 8765;
        description = "Port of the decode vLLM (the router reaches it on 127.0.0.1).";
      };
      label = mkOption {
        type = types.str;
        default = manifest.software.rtx_profile_label;
        description = "Run label. The log is `stateDir`/results/serve-<label>.log.";
      };
      expectBanners = mkOption {
        type = types.listOf types.str;
        default = expectBanners;
        description = "rtxopt banners that every start must print (EXPECT_BANNERS in configs/rtx-decode.env).";
      };
      readyTimeoutSec = mkOption {
        type = types.ints.positive;
        default = 1800;
        description = ''
          Time a start may take to answer /v1/models. The first start compiles FlashInfer,
          Inductor and Triton kernels and captures CUDA graphs; a warm start is about 2 minutes.
        '';
      };
    };

    router = {
      port = mkOption {
        type = types.port;
        default = 8790;
        description = "Port of the public router endpoint.";
      };
      listenAddress = mkOption {
        type = types.str;
        default = "0.0.0.0";
        description = "Address of the router socket.";
      };
      openFirewall = mkOption {
        type = types.bool;
        default = false;
        description = "Open `router.port` in the firewall.";
      };
      python = mkOption {
        type = types.package;
        default = defaultPackages.pd-router-python;
        defaultText = literalExpression "tt-stack-pub pd-router-python";
        description = "Interpreter of the router (nixpkgs Python; no torch).";
      };
    };
  };

  config = mkIf cfg.enable {
    assertions = [
      {
        assertion = cfg.draftVocabFile != null;
        message = ''
          services.tt-stack-pub.pd-decode.draftVocabFile is not set. Set it to a draft vocabulary
          ranking (.npy with a .json sidecar), for example the public ranking:
            draftVocabFile = "''${tt-stack-pub.packages.x86_64-linux.draft-vocab-public}/thinkingcap-freq-rank.npy";
        '';
      }
      {
        assertion = cfg.draftVocabFile == null || hasSuffix ".npy" cfg.draftVocabFile;
        message = "services.tt-stack-pub.pd-decode.draftVocabFile must be a .npy file (with a .json sidecar of the same stem).";
      }
      {
        assertion = config.hardware.nvidia.enabled or (elem "nvidia" config.services.xserver.videoDrivers);
        message = ''
          services.tt-stack-pub.pd-decode needs the NVIDIA driver (CUDA 13 capable). Enable it, for
          example with services.xserver.videoDrivers = [ "nvidia" ] and hardware.nvidia.package,
          or import the gpu-p2p module.
        '';
      }
      {
        assertion = !(any (a: hasPrefix "--token-log" a) routerArgs);
        message = "pd-router: --token-log writes the token ids of every prompt and answer. It is not allowed.";
      }
    ];

    users.users = mkIf isDefaultUser {
      pd-decode = {
        isSystemUser = true;
        group = cfg.group;
        home = cfg.stateDir;
        extraGroups = [ "video" ];
      };
    };
    users.groups = mkIf (cfg.group == "pd-decode") { pd-decode = { }; };

    # The wheel executables (nvcc, ptxas, ninja) are foreign binaries.
    programs.nix-ld.enable = true;
    programs.nix-ld.libraries = [
      pkgs.stdenv.cc.cc.lib
      pkgs.zlib
    ];

    networking.firewall.allowedTCPPorts = optional cfg.router.openFirewall cfg.router.port;

    systemd.tmpfiles.rules = [
      "d ${d} 0750 ${cfg.user} ${cfg.group} - -"
    ]
    ++ map (s: "d ${d}/${s} 0750 ${cfg.user} ${cfg.group} - -") stateSubdirs;

    systemd.services.pd-decode-weights = mkIf fetchWeights {
      description = "Download the decode checkpoint ${cfg.decodeModel.repo}@${cfg.decodeModel.revision}";
      wants = [ "network-online.target" ];
      after = [ "network-online.target" ];
      before = [
        "pd-rtx-decode.service"
        "pd-router.service"
      ];
      wantedBy = [ "multi-user.target" ];
      unitConfig.RequiresMountsFor = [ d ];
      environment = {
        HF_HOME = hfHome;
        HF_HUB_DISABLE_TELEMETRY = "1";
        HF_HUB_DISABLE_PROGRESS_BARS = "1";
      };
      serviceConfig = {
        Type = "oneshot";
        RemainAfterExit = true;
        User = cfg.user;
        Group = cfg.group;
        ExecStart = "${weightsFetch}";
        TimeoutStartSec = "infinity";
        Restart = "on-failure";
        RestartSec = 60;
      };
    };

    systemd.services.pd-handoff-broker = {
      description = "P/D handoff broker: wire receiver and memfd arena";
      wants = [ "network-online.target" ];
      after = [ "network-online.target" ];
      before = [ "pd-rtx-decode.service" ];
      wantedBy = [ "multi-user.target" ];
      unitConfig.RequiresMountsFor = [ d ];
      environment = baseEnv // {
        PYTHONPATH = "${xxhash312}:${pdSplit}/transport";
      };
      serviceConfig = {
        User = cfg.user;
        Group = cfg.group;
        ExecStart = escapeShellArgs (
          [
            "${venv}/bin/python3"
            "-u"
            "${pdSplit}/transport/broker.py"
            "--bind"
            "0.0.0.0"
            "--port"
            (toString cfg.broker.port)
            "--arena-mb"
            (toString cfg.broker.arenaMiB)
            "--ranks"
            brokerEnvFile.PD_RANKS
            "--name"
            brokerEnvFile.PD_BROKER_NAME
          ]
          ++ filter (a: a != "") (splitString " " (brokerEnvFile.PD_BROKER_ARGS or ""))
        );
        StandardOutput = "append:${results}/pd-broker.log";
        StandardError = "append:${results}/pd-broker.log";
        Restart = "on-failure";
        RestartSec = 10;
        LimitNOFILE = 524288;
      };
    };

    systemd.services.pd-rtx-decode = {
      description = "RTX decode vLLM (P/D split, ${cfg.decode.label})";
      requires = optional fetchWeights "pd-decode-weights.service";
      wants = [
        "pd-handoff-broker.service"
        "network-online.target"
      ];
      after = [
        "pd-handoff-broker.service"
        "network-online.target"
      ]
      ++ optional fetchWeights "pd-decode-weights.service";
      wantedBy = [ "multi-user.target" ];
      unitConfig.RequiresMountsFor = [ d ] ++ optional (cfg.modelDir != null) cfg.modelDir;
      environment =
        baseEnv
        // {
          HF_HUB_OFFLINE = "1";
          PYTHONPATH = concatStringsSep ":" [
            "${cfg.rtxopt}"
            "${pdSplit}/guard"
            xxhash312
            "${pdSplit}/connector"
            "${pdSplit}/transport"
          ];
        }
        // decodeEnvFromConfigs;
      serviceConfig = {
        User = cfg.user;
        Group = cfg.group;
        SupplementaryGroups = [ "video" ];
        RuntimeDirectory = "pd-rtx-decode";
        ExecStartPre = [
          "${draftVocabCheck}"
          "${pkgs.bash}/bin/sh -c '${pkgs.coreutils}/bin/stat -c %%s ${log} > /run/pd-rtx-decode/log-offset 2>/dev/null || echo 0 > /run/pd-rtx-decode/log-offset'"
        ];
        ExecStart = escapeShellArgs (
          [
            "${venv}/bin/python3.12"
            "${venv}/bin/vllm"
            "serve"
            modelDir
          ]
          ++ decodeArgs
          ++ [
            "--kv-transfer-config"
            (builtins.toJSON kvTransferConfig)
          ]
        );
        ExecStartPost = "${readiness}";
        StandardOutput = "append:${log}";
        StandardError = "append:${log}";
        # SIGINT lets vLLM drain running requests.
        KillSignal = "SIGINT";
        TimeoutStartSec = cfg.decode.readyTimeoutSec + 60;
        TimeoutStopSec = 120;
        Restart = "on-failure";
        RestartSec = 60;
        LimitNOFILE = 524288;
      };
    };

    # The socket keeps the router port open across router restarts
    # (router.py takes the socket from systemd), so clients wait in the
    # backlog instead of a refused connection.
    systemd.sockets.pd-router = {
      description = "P/D router listening socket";
      wantedBy = [ "sockets.target" ];
      socketConfig = {
        ListenStream = "${cfg.router.listenAddress}:${toString cfg.router.port}";
        Backlog = 1024;
        NoDelay = true;
      };
    };

    systemd.services.pd-router = {
      description = "P/D router (TT prefill, RTX decode)";
      requires = [ "pd-router.socket" ] ++ optional fetchWeights "pd-decode-weights.service";
      # The router also serves TT-only traffic, so it does not require the decode.
      wants = [
        "network-online.target"
        "pd-rtx-decode.service"
      ];
      after = [
        "pd-router.socket"
        "network-online.target"
        "pd-rtx-decode.service"
      ]
      ++ optional fetchWeights "pd-decode-weights.service";
      wantedBy = [ "multi-user.target" ];
      unitConfig.RequiresMountsFor = [ d ] ++ optional (cfg.modelDir != null) cfg.modelDir;
      environment = {
        # The router directory only, as in production.
        PYTHONPATH = "${pdSplit}/router";
        PYTHONUNBUFFERED = "1";
        HF_HUB_OFFLINE = "1";
        TRANSFORMERS_OFFLINE = "1";
        HF_HOME = "/var/cache/pd-router";
      };
      serviceConfig = {
        User = cfg.user;
        Group = cfg.group;
        ExecStart = escapeShellArgs (
          [
            "${cfg.router.python}/bin/python3"
            "-u"
            "${pdSplit}/router/router.py"
            "--tokenizer"
            modelDir
          ]
          ++ routerArgs
        );
        StandardOutput = "append:${results}/pd-router.log";
        StandardError = "append:${results}/pd-router.log";
        Restart = "on-failure";
        RestartSec = 5;
        CacheDirectory = "pd-router";
        NoNewPrivileges = true;
        PrivateTmp = true;
        ProtectSystem = "strict";
        ProtectHome = "read-only";
        ReadWritePaths = [ results ];
        ProtectKernelTunables = true;
        ProtectKernelModules = true;
        ProtectControlGroups = true;
        # AF_UNIX: the router asks the broker (abstract socket) whether a handoff is complete.
        RestrictAddressFamilies = [
          "AF_UNIX"
          "AF_INET"
          "AF_INET6"
        ];
        LockPersonality = true;
      };
    };

    # The router never keeps request content. If an earlier --token-log run
    # left a token log in results/, overwrite and delete it.
    systemd.services.pd-router-token-log-purge = {
      description = "Delete a P/D router token log (stored request content)";
      wantedBy = [ "multi-user.target" ];
      after = [ "pd-router.service" ];
      unitConfig = {
        RequiresMountsFor = [ results ];
        ConditionPathExists = "${results}/token-log";
      };
      path = [
        pkgs.coreutils
        pkgs.findutils
      ];
      script = ''
        dir=${escapeShellArg "${results}/token-log"}
        find "$dir" -type f -exec shred --iterations=1 --zero --remove {} +
        rm -rf -- "$dir"
      '';
      serviceConfig = {
        Type = "exec";
        IOSchedulingClass = "idle";
        Nice = 19;
      };
    };
  };
}
