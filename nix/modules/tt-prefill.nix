{
  config,
  lib,
  pkgs,
  ...
}:

# NixOS module: the TT prefill server of the P/D split (vLLM on 2x Blackhole P150a, TP=2).
#
# It runs one Docker container from the published serving image. The image has all
# serving code in it, so the unit mounts no code files. It mounts only:
#   the two card devices, the 1 GiB hugepage mount, the checkpoint (it also holds the MTP head)
#   and the two caches.
#
# The environment and the vLLM arguments come from configs/tt-serving.env and
# configs/tt-serving.args.json. This module only fills their ${...} placeholders.
#
# Units:
#   tt-prefill-weights.service   downloads the pinned checkpoints (oneshot)
#   tt-prefill-image.service     pulls or loads the pinned image and checks its layers (oneshot)
#   tt-prefill.service           the serving container
#   tt-prefill-watchdog.timer    restarts a server that stops answering /metrics for 10 minutes
#
# Card hardware (driver, hugepages, udev) is in tt-host.nix. This module requires it.

let
  cfg = config.services.tt-stack-pub.tt-prefill;
  inherit (lib) mkEnableOption mkIf mkOption types;

  # The client of the same Docker that virtualisation.docker runs.
  docker = "${config.virtualisation.docker.package}/bin/docker";
  name = cfg.containerName;

  pins = builtins.fromJSON (builtins.readFile ../../tt-image/pins.json);
  pinnedLayers = builtins.toJSON pins.diff_ids;
  banners = ../tt/expected-banners.json;
  weightsManifest = ../tt/weights.json;
  weights = builtins.fromJSON (builtins.readFile weightsManifest);

  # The reference that `docker run` uses.
  imageRef =
    if cfg.image.source == "nix" then
      pins.tag
    else if cfg.image.manifestDigest != null then
      let
        m = builtins.match "(.*):[^/:]+" cfg.image.reference;
      in
      "${if m == null then cfg.image.reference else lib.head m}@${cfg.image.manifestDigest}"
    else
      cfg.image.reference;

  # ---- configs/tt-serving.env and configs/tt-serving.args.json with the placeholders filled ----
  placeholders = {
    MODEL_DIR = cfg.modelDir;
    TT_CACHE_DIR = cfg.ttCacheDir;
    TT_METAL_CACHE = cfg.ttMetalCache;
    MTP_WEIGHTS_DIR = cfg.mtpWeightsDir;
    DECODE_HOST = cfg.decodeHost;
    PREFIX_MAX_SNAPSHOTS = cfg.prefixMaxSnapshots;
    TT_PORT = toString cfg.port;
  };
  fill =
    s:
    let
      out = builtins.replaceStrings (map (k: "\${${k}}") (lib.attrNames placeholders)) (lib.attrValues placeholders) s;
    in
    if lib.hasInfix "\${" out then
      throw "tt-prefill: unknown placeholder in '${s}'. The module fills only: ${lib.concatStringsSep ", " (lib.attrNames placeholders)}"
    else
      out;

  envLines = lib.filter (l: l != "" && !(lib.hasPrefix "#" l)) (
    map lib.trim (lib.splitString "\n" (builtins.readFile cfg.envFile))
  );
  envArgs = lib.concatMap (l: [
    "-e"
    (fill l)
  ]) envLines;
  vllmArgs = map fill (builtins.fromJSON (builtins.readFile cfg.argsFile));

  # Host directories, mounted at the same path in the container (the env and args use host paths).
  volumes = lib.unique [
    cfg.modelDir
    cfg.mtpWeightsDir
    cfg.ttCacheDir
    cfg.ttMetalCache
  ];

  dockerRunArgv = [
    "run"
    "--name"
    name
    "--network"
    "host"
    "--shm-size"
    "2g"
    "--cap-add"
    "CAP_SYS_NICE"
    "--stop-timeout"
    "60"
    "--memory"
    cfg.containerMemory
    "--log-driver"
    "json-file"
    "--log-opt"
    "max-size=1g"
    "--log-opt"
    "max-file=1"
  ]
  ++ lib.concatMap (d: [
    "--device"
    d
  ]) cfg.devices
  ++ [
    "-v"
    "/dev/hugepages-1G:/dev/hugepages-1G"
  ]
  ++ lib.concatMap (v: [
    "-v"
    "${v}:${v}"
  ]) volumes
  ++ envArgs
  ++ [
    imageRef
    "python3"
    "-m"
    "vllm.entrypoints.openai.api_server"
  ]
  ++ vllmArgs;

  # ---- image: present, and its layers are the pinned layers ----
  # The diff_ids do not change when a registry compresses the layers, and they do not depend
  # on the Docker image store (classic or containerd). So they are the check for a pulled
  # image and for a loaded image (see tt-image/README.md).
  imageCheck = ''
    image_ok() {
      local layers id
      layers=$(${docker} image inspect -f '{{json .RootFS.Layers}}' ${lib.escapeShellArg imageRef} 2>/dev/null) || return 1
      id=$(${docker} image inspect -f '{{.Id}}' ${lib.escapeShellArg imageRef} 2>/dev/null || true)
      if [ "$layers" != ${lib.escapeShellArg pinnedLayers} ]; then
        echo "tt-prefill-image: ${imageRef} (id $id) does not have the ${toString (builtins.length pins.diff_ids)} pinned layers of tt-image/pins.json" >&2
        return 2
      fi
      echo "tt-prefill-image: ${imageRef} has the pinned layers (id $id; pinned config ${pins.config})"
      return 0
    }
  '';

  imageScript = pkgs.writeShellScript "tt-prefill-image" ''
    set -uo pipefail
    ${imageCheck}
    if image_ok; then exit 0; fi
    ${
      if cfg.image.source == "nix" then
        ''
          echo "tt-prefill-image: loading ${cfg.image.package} into docker"
          if ! (set -o pipefail; ${pkgs.gnutar}/bin/tar -C ${cfg.image.package} -c . | ${docker} load); then
            echo "tt-prefill-image: docker load failed" >&2
            exit 1
          fi
        ''
      else
        ''
          echo "tt-prefill-image: pulling ${imageRef}"
          if ! ${docker} ${
            lib.optionalString (cfg.image.dockerConfigDir != null) "--config ${lib.escapeShellArg cfg.image.dockerConfigDir}"
          } pull ${lib.escapeShellArg imageRef}; then
            echo "tt-prefill-image: docker pull failed. If the registry needs a login, set image.dockerConfigDir, or use image.source = \"nix\"." >&2
            exit 1
          fi
        ''
    }
    image_ok || exit 1
  '';

  # ---- ExecCondition: do not touch the cards while another process has them open ----
  # Exit 1 skips the start cleanly: no failure, no restart, no start-limit count.
  holdGuardScript = pkgs.writeShellScript "tt-prefill-hold-guard" ''
    set -uo pipefail
    own=$(${docker} inspect -f '{{.Id}}' ${name} 2>/dev/null || true)
    for pf in /proc/driver/tenstorrent/*/pids; do
      [ -r "$pf" ] || continue
      while read -r pid; do
        [ -n "$pid" ] && [ -d "/proc/$pid" ] || continue
        if [ -n "$own" ] && grep -q "$own" "/proc/$pid/cgroup" 2>/dev/null; then continue; fi
        echo "tt-prefill-hold-guard: pid $pid ($(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | cut -c1-120)) has $pf open, not starting" >&2
        exit 1
      done < "$pf"
    done
    exit 0
  '';

  # ---- ExecStop / ExecStartPost: drain through pd-router on a planned stop (routerHold.url set) ----
  # The stop first asks pd-router to hold its TT breaker open (POST /router/tt-hold), so the router
  # sends new requests to the RTX side instead of a TT server that is about to stop. Then it waits
  # until TT has nothing running or waiting and the router has no TT request in flight (at most
  # routerHold.drainSeconds), and only then stops the container. After readiness, ExecStartPost
  # releases the hold; the router's probes close the breaker and --tt-drain moves work back.
  # Every router call fails open: an unreachable router, or one without the endpoint, never blocks a
  # stop or a start, and the hold's TTL ends a hold that is never released.
  holdCurl = "${pkgs.curl}/bin/curl -sS --max-time 5 -H 'Content-Type: application/json'";
  holdUrl = "${toString cfg.routerHold.url}/router/tt-hold";
  drainStopScript = pkgs.writeShellScript "tt-prefill-drain-and-stop" ''
    set -u
    if ${holdCurl} -X POST "${holdUrl}" -o /dev/null -w '%{http_code}' \
        -d '{"hold": true, "reason": "tt-prefill stop", "ttl_s": ${toString cfg.routerHold.ttlSeconds}}' \
        | grep -qx 200; then
      echo "tt-drain: pd-router holds TT; draining"
      deadline=$(( $(date +%s) + ${toString cfg.routerHold.drainSeconds} ))
      while :; do
        local_busy=$(${pkgs.curl}/bin/curl -s --max-time 3 "http://127.0.0.1:${toString cfg.port}/metrics" \
          | ${pkgs.gawk}/bin/awk '/^vllm:num_requests_(running|waiting)[{ ]/ { n += $NF; seen = 1 }
                                  END { if (seen) printf "%d", n }')
        router_busy=$(${holdCurl} "${holdUrl}" | ${pkgs.jq}/bin/jq -r '.tt_inflight.total // 0' 2>/dev/null || echo 0)
        # No metrics answer: stop at once only if the container is gone, or the router has
        # nothing in flight on TT. A slow but live TT keeps its drain budget.
        if [ -z "$local_busy" ]; then
          if [ "$(${docker} inspect -f '{{.State.Running}}' ${name} 2>/dev/null)" != true ]; then
            echo "tt-drain: TT container not running; nothing to drain"
            break
          fi
          if [ "''${router_busy:-0}" = 0 ]; then
            echo "tt-drain: TT metrics silent, router has nothing in flight on TT"
            break
          fi
        elif [ "$local_busy" = 0 ] && [ "''${router_busy:-0}" = 0 ]; then
          echo "tt-drain: TT idle (local=0 router=0)"
          break
        fi
        if [ "$(date +%s)" -ge "$deadline" ]; then
          echo "tt-drain: ${toString cfg.routerHold.drainSeconds}s drain budget spent (local=''${local_busy:-silent} router=$router_busy); stopping anyway"
          break
        fi
        sleep 2
      done
    else
      echo "tt-drain: pd-router hold not placed (router down or too old); stopping without a drain"
    fi
    exec ${docker} stop -t 60 ${name}
  '';
  releaseHoldScript = pkgs.writeShellScript "tt-prefill-release-router-hold" ''
    ${holdCurl} -X POST "${holdUrl}" -o /dev/null -d '{"hold": false}' \
      && echo "tt-drain: pd-router hold released" \
      || echo "tt-drain: could not release the pd-router hold; its TTL ends it"
    exit 0
  '';

  # ---- ExecStartPre 1: stop an old container gracefully ----
  # Never `docker rm -f` a live container: SIGKILL during device work can wedge the cards.
  stopScript = pkgs.writeShellScript "tt-prefill-stop-old" ''
    set -uo pipefail
    if ${docker} inspect ${name} >/dev/null 2>&1; then
      if [ "$(${docker} inspect -f '{{.State.Running}}' ${name} 2>/dev/null)" = "true" ]; then
        echo "tt-prefill: ${name} is running; graceful stop (up to 90 s)"
        ${docker} stop -t 90 ${name} >/dev/null 2>&1 || true
      fi
      ${docker} rm ${name} >/dev/null 2>&1 || true
    fi
    mkdir -p /run/tt-prefill
    # A cold start (empty tensor cache) converts the weights first. The readiness check
    # then uses coldStartTimeoutSec, not startTimeoutSec.
    if [ -z "$(find ${lib.escapeShellArg cfg.ttCacheDir} -mindepth 1 -print -quit 2>/dev/null)" ]; then
      echo cold > /run/tt-prefill/start
    else
      echo warm > /run/tt-prefill/start
    fi
  '';

  # ---- ExecStartPre 2: open the mesh the engine opens; reset the cards only when nothing holds them ----
  nDev = builtins.length cfg.devices;
  probeScript = pkgs.writeShellScript "tt-prefill-probe-cards" ''
    set -uo pipefail
    expected=${toString nDev}
    echo "tt-prefill-probe: opening a 1x$expected mesh (the shape the engine opens)"
    for attempt in 1 2 3; do
      # Capture, then match. `docker run | grep -q` fails a healthy probe under pipefail (SIGPIPE).
      out=$(${docker} run --rm ${
        lib.concatMapStringsSep " " (d: "--device ${lib.escapeShellArg d}") cfg.devices
      } -v /dev/hugepages-1G:/dev/hugepages-1G -e HOME=/tmp ${lib.escapeShellArg imageRef} \
        timeout 120 python3 -c "
    import ttnn, torch
    n = ttnn.GetNumAvailableDevices()
    assert n == $expected, f'mesh has {n} devices, expected $expected'
    m = ttnn.open_mesh_device(ttnn.MeshShape(1, $expected))
    t = ttnn.from_torch(torch.ones(32, 32), device=m, mesh_mapper=ttnn.ReplicateTensorToMesh(m))
    s = float(ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(m, dim=0)).sum())
    ttnn.close_mesh_device(m)
    assert s == 1024.0 * $expected, f'unexpected sum {s}'
    print('probe ok')
    " 2>&1 || true)
      case "$out" in
        *"probe ok"*)
          echo "tt-prefill-probe: mesh opened OK"
          exit 0
          ;;
      esac
      echo "tt-prefill-probe: probe failed, last 10 lines:"
      printf '%s\n' "$out" | tail -10 | sed 's/^/tt-prefill-probe:   /'

      # Reset guard. A board reset kills any other process that has the cards open.
      busy=""
      for pf in /proc/driver/tenstorrent/*/pids; do
        [ -s "$pf" ] && busy="$busy $(tr '\n' ' ' < "$pf")"
      done
      others=$(${docker} ps --format '{{.Names}}' 2>/dev/null | grep -vx ${name} || true)
      if [ -n "''${busy// /}" ] || [ -n "$others" ]; then
        echo "tt-prefill-probe: REFUSING to reset: card users (pids:''${busy:- none}) or other containers: $others" >&2
        echo "tt-prefill-probe: the cards may be busy, not broken. Stop those first." >&2
        exit 1
      fi
      echo "tt-prefill-probe: nothing holds the cards; tt-smi -r (attempt $attempt of 3)"
      ${config.services.tt-stack-pub.tt-host.package.tt-smi}/bin/tt-smi -r >/dev/null 2>&1 || true
      sleep 30
    done
    echo "tt-prefill-probe: the mesh did not open after 3 resets" >&2
    exit 1
  '';

  # ---- ExecStart ----
  startScript = pkgs.writeShellScript "tt-prefill-start" ''
    set -uo pipefail
    ${imageCheck}
    image_ok || exit 1
    exec ${docker} ${lib.escapeShellArgs dockerRunArgv}
  '';

  # ---- ExecStartPost: the server answers a completion, and its boot log has the expected banners ----
  servedName =
    let
      i = lib.lists.findFirstIndex (a: a == "--served-model-name") null vllmArgs;
    in
    if i == null then "default" else builtins.elemAt vllmArgs (i + 1);
  readinessScript = pkgs.writeShellScript "tt-prefill-readiness" ''
    set -uo pipefail
    port=${toString cfg.port}
    if [ "$(cat /run/tt-prefill/start 2>/dev/null)" = cold ]; then
      timeout_sec=${toString cfg.coldStartTimeoutSec}
    else
      timeout_sec=${toString cfg.startTimeoutSec}
    fi
    echo "tt-prefill-readiness: waiting up to ''${timeout_sec}s for ${servedName} on port $port"
    start=$(date +%s)
    seen_running=0
    while true; do
      elapsed=$(( $(date +%s) - start ))
      if [ "$elapsed" -ge "$timeout_sec" ]; then
        echo "tt-prefill-readiness: no answer after ''${timeout_sec}s" >&2
        exit 1
      fi
      # One percent sign: curl reads "%%" as a literal "%".
      code=$(${pkgs.curl}/bin/curl -s -o /dev/null --max-time 30 -w '%{http_code}' -X POST \
        "http://127.0.0.1:$port/v1/completions" -H 'Content-Type: application/json' \
        -d '{"model": "${servedName}", "prompt": "ping", "max_tokens": 2}' 2>/dev/null || true)
      if [ "$code" = 200 ]; then
        echo "tt-prefill-readiness: endpoint answers after ''${elapsed}s"
        break
      fi
      # Stop early when the container has exited. Type=simple runs this before docker has
      # created the container, so "missing" is a fault only after a grace time.
      running=$(${docker} inspect -f '{{.State.Running}}' ${name} 2>/dev/null | tr -d '[:space:]' || true)
      [ -n "$running" ] || running=missing
      [ "$running" = true ] && seen_running=1
      if [ "$running" = missing ] && [ "$seen_running" = 0 ] && [ "$elapsed" -lt 120 ]; then
        sleep 5
        continue
      fi
      if [ "$running" != true ]; then
        rc=$(${docker} inspect -f '{{.State.ExitCode}}' ${name} 2>/dev/null | tr -d '[:space:]' || true)
        echo "tt-prefill-readiness: container ${name} is not running (state=$running exit=''${rc:-?}) after ''${elapsed}s; last 40 log lines:" >&2
        ${docker} logs --tail 40 ${name} 2>&1 | sed 's/^/tt-prefill-readiness:   /' >&2
        exit 1
      fi
      sleep 5
    done

    ${docker} logs ${name} 2>&1 | ${pkgs.python3}/bin/python3 ${../tt/check-banners.py} ${banners} || exit 1

    root=$(${pkgs.curl}/bin/curl -sf --max-time 10 "http://127.0.0.1:$port/v1/models" | ${pkgs.jq}/bin/jq -r '.data[0].root // empty' || true)
    if [ "$root" != ${lib.escapeShellArg cfg.modelDir} ]; then
      echo "tt-prefill-readiness: REFUSING the server: it serves '$root', not ${cfg.modelDir}" >&2
      exit 1
    fi
    echo "tt-prefill-readiness: ${servedName} is ready and runs the published configuration"
  '';

  # ---- watchdog ----
  watchdogScript = pkgs.writeShellScript "tt-prefill-watchdog" ''
    set -uo pipefail
    state=/run/tt-prefill/watchdog-fails
    mkdir -p /run/tt-prefill
    # Watch only an active unit. During a start the port is closed for minutes; that is normal.
    if [ "$(systemctl is-active tt-prefill.service 2>/dev/null)" != active ]; then
      echo 0 > "$state"
      exit 0
    fi
    if ${pkgs.curl}/bin/curl -sf --max-time 5 http://127.0.0.1:${toString cfg.port}/metrics >/dev/null 2>&1; then
      echo 0 > "$state"
      exit 0
    fi
    fails=$(( $(cat "$state" 2>/dev/null || echo 0) + 1 ))
    echo "$fails" > "$state"
    echo "tt-prefill-watchdog: /metrics failed ($fails in a row)" >&2
    if [ "$fails" -ge 10 ]; then
      echo "tt-prefill-watchdog: 10 failures in a row; restarting tt-prefill.service" >&2
      echo 0 > "$state"
      systemctl restart tt-prefill.service
    fi
  '';

  fetchPython = pkgs.python3.withPackages (p: [ p.huggingface-hub ]);
  fetchScript = pkgs.writeShellScript "tt-prefill-weights" ''
    set -euo pipefail
    ${lib.optionalString (cfg.huggingface.tokenFile != null) ''
      export HF_TOKEN_FILE="$CREDENTIALS_DIRECTORY/hf-token"
    ''}
    ${fetchPython}/bin/python3 -I ${../tt/fetch-weights.py} --manifest ${weightsManifest} --repo tt --dir ${lib.escapeShellArg cfg.modelDir}
  '';
in
{
  options.services.tt-stack-pub.tt-prefill = {
    enable = mkEnableOption "the TT prefill server (vLLM on Tenstorrent, P/D export to the decode host)";

    decodeHost = mkOption {
      type = types.str;
      example = "10.0.0.2";
      description = ''
        Address of the decode host on the direct link. It fills ''${DECODE_HOST} in
        QWEN36_PD_EXPORT_TARGET_ALLOW=''${DECODE_HOST}:18731: the TT server sends KV state
        only to this address and port.
      '';
    };

    port = mkOption {
      type = types.port;
      default = 8000;
      description = "Port of the OpenAI API server (fills \${TT_PORT}). The router on the decode host connects to it.";
    };

    openFirewall = mkOption {
      type = types.bool;
      default = true;
      description = "Open `port` in the firewall.";
    };

    stateDir = mkOption {
      type = types.str;
      default = "/var/lib/tt-stack-pub";
      description = "Base directory for the checkpoints and caches. Put it on a fast local disk with 60 GB or more free.";
    };

    modelDir = mkOption {
      type = types.str;
      default = "${cfg.stateDir}/models/ThinkingCap-Qwen3.8-27B-bfp4-GPTQ-tt";
      defaultText = lib.literalExpression ''"''${stateDir}/models/ThinkingCap-Qwen3.8-27B-bfp4-GPTQ-tt"'';
      description = "TT packed checkpoint (fills \${MODEL_DIR}). tt-prefill-weights.service downloads it here.";
    };

    mtpWeightsDir = mkOption {
      type = types.str;
      default = cfg.modelDir;
      defaultText = lib.literalExpression "modelDir";
      description = ''
        Directory with the MTP head (fills ''${MTP_WEIGHTS_DIR}). The MTP code reads only the
        mtp.* tensors, through model.safetensors.index.json. The 15 mtp.* tensors in shard 4 of
        the TT checkpoint are byte-identical (sha256, verified) to the ones in the FP8 source
        checkpoint bottlecapai/ThinkingCap-Qwen3.8-27B-FP8@e55ba7f6 that production pointed at.
        So the default is modelDir. Set it only to use another copy of the same tensors.
      '';
    };

    ttCacheDir = mkOption {
      type = types.str;
      default = "${cfg.stateDir}/tt-cache/thinkingcap-bfp4-g2-1x2";
      defaultText = lib.literalExpression ''"''${stateDir}/tt-cache/thinkingcap-bfp4-g2-1x2"'';
      description = ''
        Tensor cache (fills ''${TT_CACHE_DIR}; also HOME in the container). The first start
        fills it from the checkpoint. Use one directory per checkpoint and mesh.
      '';
    };

    ttMetalCache = mkOption {
      type = types.str;
      default = "${cfg.stateDir}/tt-cache/metal";
      defaultText = lib.literalExpression ''"''${stateDir}/tt-cache/metal"'';
      description = "TT-Metal kernel cache (fills \${TT_METAL_CACHE}). It is specific to the image.";
    };

    prefixMaxSnapshots = mkOption {
      type = types.str;
      default = "auto";
      description = ''
        Fills ''${PREFIX_MAX_SNAPSHOTS}. Production uses "auto" (512 GDN ids + 8 live = 520).
        The server refuses a value below that at boot.
      '';
    };

    containerName = mkOption {
      type = types.str;
      default = "tt-prefill";
      description = "Name of the Docker container.";
    };

    containerMemory = mkOption {
      type = types.str;
      default = "76g";
      description = ''
        docker run --memory. Production: 76g (52 GiB host KV tier + up to 13.2 GiB prefix
        snapshots + about 6 GiB engine; measured peak 62.9 GiB). The host needs 94 GiB RAM or more.
      '';
    };

    devices = mkOption {
      type = types.listOf types.str;
      default = [
        "/dev/tenstorrent/0"
        "/dev/tenstorrent/1"
      ];
      description = "Card device nodes for the container. The probe opens a 1 x N mesh on them.";
    };

    startTimeoutSec = mkOption {
      type = types.ints.positive;
      default = 900;
      description = "Time for a warm start (tensor cache present) to answer a completion. Production: 900 s; a warm start takes about 5 minutes.";
    };

    coldStartTimeoutSec = mkOption {
      type = types.ints.positive;
      default = 10800;
      description = ''
        Time for a cold start to answer a completion. A start is cold when ttCacheDir is empty:
        the server converts all weights into the tensor cache first.
      '';
    };

    envFile = mkOption {
      type = types.path;
      default = ../../configs/tt-serving.env;
      defaultText = lib.literalExpression "<tt-stack-pub>/configs/tt-serving.env";
      description = "Environment template. Do not change it: it is the published configuration.";
    };

    argsFile = mkOption {
      type = types.path;
      default = ../../configs/tt-serving.args.json;
      defaultText = lib.literalExpression "<tt-stack-pub>/configs/tt-serving.args.json";
      description = "vLLM argument template. Do not change it: it is the published configuration.";
    };

    image = {
      source = mkOption {
        type = types.enum [
          "registry"
          "nix"
        ];
        default = "registry";
        description = ''
          Where the serving image comes from.
          "registry": docker pull of `image.reference` (or of `image.manifestDigest`).
          "nix": docker load of `image.package`, the image that tt-image/ builds from source.
          In both cases the unit refuses an image whose layer diff_ids are not the ones in
          tt-image/pins.json.
        '';
      };

      reference = mkOption {
        type = types.str;
        default = "ghcr.io/donach/vllm-tt:k2-mr-pk3r-serve";
        description = "Registry reference for source = \"registry\".";
      };

      manifestDigest = mkOption {
        type = types.nullOr (types.strMatching "sha256:[0-9a-f]{64}");
        default = null;
        description = ''
          Manifest digest for source = "registry". If set, the unit pulls and runs
          `<repository>@<digest>` instead of the tag.
        '';
      };

      dockerConfigDir = mkOption {
        type = types.nullOr types.str;
        default = null;
        example = "/var/lib/tt-stack-pub/docker-login";
        description = ''
          Directory with a Docker config.json that holds a registry login, for a private
          registry (`docker --config DIR login ghcr.io`). Keep it out of the Nix store.
        '';
      };

      package = mkOption {
        type = types.package;
        default = (import ../../tt-image/nix/image/image.nix { }).image-serve;
        defaultText = lib.literalExpression "(import <tt-stack-pub>/tt-image/nix/image/image.nix { }).image-serve";
        description = ''
          OCI layout of the serving image, for source = "nix". The same as the flake package
          `tt-image`. Building it from source takes about 2 hours and 120 GB of disk.
        '';
      };
    };

    routerHold = {
      url = mkOption {
        type = types.nullOr types.str;
        default = null;
        example = "http://decode-host:8790";
        description = ''
          pd-router base URL. Set: every stop of tt-prefill.service (a deploy restart too) holds
          the router's TT breaker open (POST /router/tt-hold), drains TT, then stops the container;
          readiness releases the hold. The router must list this host in --tt-hold-allow, or it
          answers 403 and the stop goes ahead without a drain. null: the unit stops the container
          at once, as before.
        '';
      };
      ttlSeconds = mkOption {
        type = types.ints.positive;
        default = 1800;
        description = "Hold TTL: the router ends a hold that is never released after this long (covers a cold boot).";
      };
      drainSeconds = mkOption {
        type = types.ints.positive;
        default = 120;
        description = "Longest wait for TT's running and waiting requests to finish before the container is stopped anyway.";
      };
    };

    huggingface = {
      fetch = mkOption {
        type = types.bool;
        default = true;
        description = ''
          Run tt-prefill-weights.service before the server: download the pinned checkpoints
          into modelDir and check every file hash. false: you supply the files.
        '';
      };

      tokenFile = mkOption {
        type = types.nullOr types.str;
        default = null;
        example = "/var/lib/tt-stack-pub/secrets/hf-token";
        description = ''
          File with a Hugging Face read token. The TT checkpoint repository is gated ("auto"
          approval): log in on huggingface.co, accept the terms on the model page, then create
          a read token. The unit reads the file as a systemd credential; keep it out of the Nix store
          (for example mode 0400, owner root).
        '';
      };
    };
  };

  config = mkIf cfg.enable {
    assertions = [
      {
        assertion = config.services.tt-stack-pub.tt-host.enable;
        message = "services.tt-stack-pub.tt-prefill needs services.tt-stack-pub.tt-host.enable (driver, hugepages, device nodes).";
      }
      {
        assertion = cfg.decodeHost != "" && !(lib.hasInfix "*" cfg.decodeHost) && !(lib.hasInfix "," cfg.decodeHost);
        message = "services.tt-stack-pub.tt-prefill.decodeHost must be one address: no wildcard, no list.";
      }
    ];

    virtualisation.docker.enable = true;
    networking.firewall.allowedTCPPorts = lib.optional cfg.openFirewall cfg.port;

    systemd.tmpfiles.rules = [
      "d ${cfg.stateDir} 0755 root root -"
      "d ${cfg.ttCacheDir} 0755 root root -"
      "d ${cfg.ttMetalCache} 0755 root root -"
    ];

    systemd.services.tt-prefill-weights = mkIf cfg.huggingface.fetch {
      description = "Download the pinned TT checkpoint";
      wants = [ "network-online.target" ];
      after = [ "network-online.target" ];
      environment.HF_HOME = "${cfg.stateDir}/hf-home";
      serviceConfig = {
        Type = "oneshot";
        RemainAfterExit = true;
        TimeoutStartSec = "infinity";
        ExecStart = "${fetchScript}";
        LoadCredential = lib.optional (cfg.huggingface.tokenFile != null) "hf-token:${cfg.huggingface.tokenFile}";
      };
    };

    systemd.services.tt-prefill-image = {
      description = "Pull or load the pinned TT serving image";
      wants = [ "network-online.target" ];
      after = [
        "network-online.target"
        "docker.service"
      ];
      requires = [ "docker.service" ];
      serviceConfig = {
        Type = "oneshot";
        RemainAfterExit = true;
        TimeoutStartSec = "3h";
        ExecStart = "${imageScript}";
      };
    };

    systemd.services.tt-prefill = {
      description = "TT prefill server (vLLM, Qwen3.8-27B, 2x P150a TP=2, P/D export)";
      wantedBy = [ "multi-user.target" ];
      # Three failed starts in 30 minutes and the unit stops. A cause that a reset cannot fix
      # must not become an endless loop of board resets.
      startLimitBurst = 3;
      startLimitIntervalSec = 1800;
      wants = [ "network-online.target" ];
      requires = [
        "docker.service"
        "tenstorrent-inventory.service"
        "tt-prefill-image.service"
      ]
      ++ lib.optional cfg.huggingface.fetch "tt-prefill-weights.service";
      after = [
        "network-online.target"
        "docker.service"
        "tenstorrent-inventory.service"
        "tt-prefill-image.service"
      ]
      ++ lib.optional cfg.huggingface.fetch "tt-prefill-weights.service";
      serviceConfig = {
        Type = "simple";
        Restart = "on-failure";
        RestartSec = "30s";
        # The ExecStartPre probe (up to about 8 min) plus the longest readiness wait.
        TimeoutStartSec = "${toString (cfg.coldStartTimeoutSec + 600)}s";
        TimeoutStopSec =
          if cfg.routerHold.url == null then "90s" else "${toString (cfg.routerHold.drainSeconds + 90)}s";
        ExecCondition = "${holdGuardScript}";
        ExecStartPre = [
          "${stopScript}"
          "${probeScript}"
        ];
        ExecStart = "${startScript}";
        ExecStartPost =
          if cfg.routerHold.url == null then
            "${readinessScript}"
          else
            [
              "${readinessScript}"
              "${releaseHoldScript}"
            ];
        ExecStop = if cfg.routerHold.url == null then "${docker} stop -t 60 ${name}" else "${drainStopScript}";
      };
    };

    systemd.services.tt-prefill-watchdog = {
      description = "Restart tt-prefill.service when /metrics fails for 10 minutes";
      serviceConfig = {
        Type = "oneshot";
        ExecStart = "${watchdogScript}";
      };
    };
    systemd.timers.tt-prefill-watchdog = {
      wantedBy = [ "timers.target" ];
      timerConfig = {
        OnBootSec = "5min";
        OnUnitActiveSec = "60s";
      };
    };
  };
}
