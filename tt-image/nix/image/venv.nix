# Stage 3: the prod image's /opt/venv Python environment, except ttnn, built offline inside the
# digest-pinned release base.
#
#   nix build -f nix/image/venv.nix venv --max-jobs 1 --cores 12 --option sandbox true
#   nix build -f nix/image/venv.nix gate-import      # gate 3b (needs stage 2's build)
#
# What the image did (docker/Dockerfile.vllm-tt-src stage 2, then the k2..pk3r chain, which only
# ever touches ttnn/ and /opt/tt-metal-src): in the release base's venv,
#   uv pip install torch==2.11.0 torchvision==0.26.0   (pytorch CPU index)
#   uv pip install transformers accelerate "numpy<2" safetensors pytest pytest-timeout
#   source docs/install-vllm-tt.sh: common.txt of vllm 0.26.0 under docs/vllm-overrides.txt, torchvision again,
#     VLLM_TARGET_DEVICE=empty uv pip install --no-deps --no-binary vllm vllm==0.26.0 (PyPI sdist),
#     uv pip install -e .  (the plugin, editable, /opt/vllm-tt-plugin)
# Here: every wheel the image ended up with is a pinned fixed-output fetch (venv-lock.json, made by
# gen-venv-lock.py from the image's own dist-info), installed with the same uv the image used (0.12.9, the
# PyPI wheel, NOT the base's 0.9.26: the image ran `pip install uv` first) with --no-index --no-deps
# --require-hashes; vllm and the plugin are then built from their pinned sources with the pinned build
# helpers on PYTHONPATH (the isolated build environment the image's uv made, offline).
#
# The base is a parameter (`baseRuntime`): a nixpkgs-built rootfs later only changes that.
{
  pkgs ? import (builtins.fetchTree {
    type = "git";
    url = "https://github.com/NixOS/nixpkgs";
    rev = "0e251e24a4f24e036a084b6b4b2d2491af4167f4";
    narHash = "sha256-yNJd40f11EzXBjSByCB7IPpeFFAdeoSKKM67dGkfFoU=";
  }) { system = "x86_64-linux"; },
  srcHash ? "sha256-KiCrP43+jeMr2jvqr5YPP80AtebLMJlEHx+aUg18DzQ=",
}:
let
  inherit (pkgs) lib;
  baseRuntime = pkgs.callPackage ./base.nix { layersLock = ./base-layers-runtime.json; };
  inBase = pkgs.callPackage ./in-base-rw.nix { };
  src = pkgs.callPackage ./src.nix { outputHash = srcHash; };
  stage2 = import ./stage2.nix { inherit pkgs srcHash; };

  lock = builtins.fromJSON (builtins.readFile ./venv-lock.json);
  sitePackages = "opt/venv/lib/python3.10/site-packages";

  fetchPin =
    w:
    pkgs.fetchurl {
      name = w.file;
      inherit (w) url sha256;
    };
  wheelFiles = map (w: {
    inherit (w) file sha256 name version;
    path = fetchPin w;
  }) lock.wheels;
  sdistPath = fetchPin lock.vllm_sdist;
  helperFiles = map (h: {
    inherit (h) file;
    path = fetchPin h;
  }) lock.build_helpers;

  # one flat directory, the uv --find-links "index": files under their real names
  wheelDir = pkgs.runCommand "tt-venv-wheels" { } ''
    mkdir $out
    ${lib.concatMapStringsSep "\n" (w: "cp ${w.path} $out/${w.file}") wheelFiles}
    cp ${sdistPath} $out/${lock.vllm_sdist.file}
  '';

  # `name==version --hash=sha256:...` for the wheels: uv refuses anything else (--require-hashes)
  requirements = pkgs.writeText "tt-venv-requirements.txt" (
    lib.concatMapStringsSep "\n" (w: "${w.name}==${w.version} --hash=sha256:${w.sha256}") wheelFiles + "\n"
  );

  # the pure-Python build helpers, unpacked for PYTHONPATH (the venv has no setuptools_scm, setuptools_rust, ...)
  buildHelpers = pkgs.runCommand "tt-venv-build-helpers" { nativeBuildInputs = [ pkgs.unzip ]; } ''
    mkdir $out
    ${lib.concatMapStringsSep "\n" (h: "unzip -q ${h.path} -d $out") helperFiles}
  '';

  # the uv binary of the PyPI wheel; the image's /usr/local/bin/uv is byte-identical to it (sha256 verified in STAGE3.md)
  uv = pkgs.runCommand "uv-${lock.uv.version}" { nativeBuildInputs = [ pkgs.unzip ]; } ''
    mkdir -p $out/bin
    unzip -p ${fetchPin lock.uv} 'uv-${lock.uv.version}.data/scripts/uv' > $out/bin/uv
    chmod +x $out/bin/uv
  '';

  # The plugin tree of stage 1 (commit bef89e42..., STAGED.json). Its mtimes are set in the build (the store
  # resets them), to the instant the image's checkout had, so uv_cache.json comes out the same.
  pluginTree = pkgs.runCommand "vllm-tt-plugin-tree" { } "cp -r ${src}/plugin $out";

  epoch = lib.head (lib.splitString "." lock.plugin_mtime);

  venv = inBase {
    name = "tt-image-venv";
    rootfs = baseRuntime.rootfs;
    workdir = "/w";
    splitTop = [ "opt" ];
    writable = {
      "/opt/venv" = "${baseRuntime.rootfs}/opt/venv";
      "/opt/vllm-tt-plugin" = "${pluginTree}";
    };
    binds = {
      "/usr/local/bin/uv" = "${uv}/bin/uv";
      "/wheels" = wheelDir;
      "/bh" = buildHelpers;
      "/reqs.txt" = requirements;
    };
    env = {
      PATH = "/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin";
      VIRTUAL_ENV = "/opt/venv";
      UV_NO_CACHE = "1";
      UV_PYTHON_INSTALL_DIR = "/usr/local/share/uv";
      PYTHONHASHSEED = "0";
      PYTHONDONTWRITEBYTECODE = "1";
      SOURCE_DATE_EPOCH = epoch;
    };
    script = ''
      set -eux
      V=/opt/venv; SP=$V/lib/python3.10/site-packages
      uv --version
      sha256sum /usr/local/bin/uv
      ls $SP > /out/site-packages.base.txt

      # Swap the vendor ttnn (RECORD-based removal, which is what --force-reinstall does first).
      uv pip uninstall ttnn
      ls $SP > /out/site-packages.after-uninstall.txt

      # The image's uv fetched from a registry; wheels found in a local directory make uv write a uv_cache.json
      # (freshness stamp, i.e. the time of the build) into every dist-info. A loopback HTTP "index" of the pinned
      # files is a registry as far as uv can tell: same download path, no such stamp, and no network involved.
      python3 -m http.server 8765 --bind 127.0.0.1 --directory /wheels > /w/http.log 2>&1 &
      HTTP_PID=$!
      for i in $(seq 50); do python3 -c 'import urllib.request as u; u.urlopen("http://127.0.0.1:8765/")' 2>/dev/null && break; sleep 0.2; done
      UVI="uv pip install --no-cache --no-index --find-links http://127.0.0.1:8765/"
      # 144 index wheels: pytorch CPU pair, deps, vllm's common.txt closure, pytest, ... one invocation, all REQUESTED
      $UVI --no-deps --require-hashes -r /reqs.txt

      # vLLM 0.26.0, empty target, from the PyPI sdist; build helpers on PYTHONPATH instead of an isolated env
      export PYTHONPATH=/bh
      VLLM_TARGET_DEVICE=empty $UVI --no-deps --no-binary vllm --no-build-isolation vllm==${lock.vllm_sdist.version}
      # the plugin, editable, at its image path
      # the image's checkout was made in one instant; uv_cache.json records it (before the build adds egg-info)
      find /opt/vllm-tt-plugin -exec touch -h -d @${lock.plugin_mtime} {} +
      cd /opt/vllm-tt-plugin
      $UVI --no-build-isolation -e .

      # uv stamps uv_cache.json with the *ctime* of the checkout (src/ and the project files), which no tool can set:
      # here it is the build's wall clock, so the file (and the RECORD line that hashes it) would change on every
      # build. Replace both stamps by the instant the image's checkout had (the mtime set above, the value the
      # image's own uv_cache.json holds) and fix the RECORD hash. Structure and key order stay uv's.
      python3 - <<'PY'
      import base64, glob, hashlib, json
      secs, nanos = "${lock.plugin_mtime}".split(".")
      stamp = {"secs_since_epoch": int(secs), "nanos_since_epoch": int(nanos)}
      di = glob.glob("/opt/venv/lib/python3.10/site-packages/vllm_tt_plugin-*.dist-info")[0]
      j = json.load(open(di + "/uv_cache.json"))
      j["timestamp"] = dict(stamp)
      j["directories"] = {k: dict(stamp) for k in j["directories"]}
      data = json.dumps(j, separators=(",", ":")).encode()
      open(di + "/uv_cache.json", "wb").write(data)
      line = "%s/uv_cache.json,sha256=%s,%d" % (di.rsplit("/", 1)[1], base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode(), len(data))
      rec = open(di + "/RECORD").read().split("\n")
      rec = [line if r.startswith(di.rsplit("/", 1)[1] + "/uv_cache.json,") else r for r in rec]
      open(di + "/RECORD", "w").write("\n".join(rec))
      PY
      unset PYTHONPATH
      cd /w
      kill $HTTP_PID

      uv pip list --python $V/bin/python > /out/pip-list.txt
      # the output is the venv minus ttnn (stage 2's): the new wheel's package dirs, and any leftover of the vendor one
      mkdir -p /out/opt
      cp -a --no-preserve=ownership $V /out/opt/venv
      O=/out/opt/venv/lib/python3.10/site-packages
      ls -d $O/ttnn* $O/tt_lib* $O/tracy* $O/triage* > /out/ttnn-leftovers.txt 2>&1 || true
      rm -rf $O/ttnn $O/ttnn.libs $O/tt_lib $O/tracy $O/triage $O/ttnn-*.dist-info
      find /out/opt/venv -name '*.pyc' | wc -l > /out/pyc-count.txt
    '';
  };

  # the venv with stage 2's ttnn tree laid over it, as one /opt/venv (what the image's venv is, minus ttnn's bin/tt-run)
  withTtnn = pkgs.runCommand "tt-image-venv-with-ttnn" { } ''
    mkdir -p $out
    cp -a ${venv}/opt/venv $out/venv
    chmod -R u+w $out/venv
    cp -a ${stage2.build}/${sitePackages}/. $out/venv/lib/python3.10/site-packages/
  '';

  # Gate 3b: import in the release base, stage 2's ttnn on top, no device, every symbol bound at load.
  gate-import = inBase {
    name = "tt-image-venv-gate-import";
    rootfs = baseRuntime.rootfs;
    workdir = "/w";
    splitTop = [ "opt" ];
    binds = {
      "/opt/venv" = "${withTtnn}/venv";
      "/opt/vllm-tt-plugin" = pluginTree;
      "/venv-import.py" = ./gates/venv-import.py;
    };
    env = {
      PATH = "/opt/venv/bin:/opt/openmpi-v5.0.7-ulfm/bin:/usr/local/bin:/usr/local/sbin:/usr/bin:/usr/sbin:/bin:/sbin";
      LD_LIBRARY_PATH = "/opt/openmpi-v5.0.7-ulfm/lib";
      VIRTUAL_ENV = "/opt/venv";
      VLLM_PLUGINS = "tt,tt_model_registry";
      HF_HUB_OFFLINE = "1";
      LD_BIND_NOW = "1";
      PYTHONDONTWRITEBYTECODE = "1";
    };
    script = ''
      python3 -I -c 'print("isolated python ok")'
      python3 /venv-import.py 2>&1 | grep -v -e "DEBUG" -e "^Config{" | tee /out/import.log
      test "''${PIPESTATUS[0]}" = 0
    '';
  };
in
{
  inherit
    gate-import
    withTtnn
    venv
    wheelDir
    requirements
    buildHelpers
    uv
    pluginTree
    ;
  inherit (stage2) build;
}
