# Stage 4: the prod serving image vllm-tt:k2-mr-pk3r, assembled from Nix store paths.
#
#   nix build -f nix/image/image.nix image --max-jobs 1 --cores 12 --option sandbox true
#   tar -C $(nix build -f nix/image/image.nix image --no-link --print-out-paths) -c . | docker load
#
# Lower layers: the 16 layers of the digest-pinned release base (base-layers-runtime.json), decompressed
# and checked against the prod image's own diff_ids, so they are the same layers as prod's first 16.
# On top, four layers written by mkimage.py (why not dockerTools: STAGE4.md):
#   venv     /opt/venv  = stage 3's venv + stage 2's ttnn (RUNPATH patched) + bin/tt-run;
#            base-venv files the stages removed are whited out
#   metal    /opt/tt-metal-src  = stage 1's `metal` tree
#   plugin   /opt/vllm-tt-plugin = stage 1's `plugin` tree + the setuptools egg-info `uv pip install -e` wrote
#   extras   /opt/tt-stack-{patches,patches-overlay,patches-3c,scripts}, uv 0.12.9 + patchelf 0.14.3 as `pip install uv`
#            and `apt-get install patchelf` left them (/usr/local, /usr/bin, dpkg info)
# The image config is the prod config's runtime section verbatim (images/pk3r-b0332226/prod-config.json).
# No /nix/store path ends up in the image: the trees are copied in, not referenced.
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
  stage3 = import ./venv.nix { inherit pkgs srcHash; };
  ttnnBuild = stage3.build; # stage 2's `build`
  venvLock = builtins.fromJSON (builtins.readFile ./venv-lock.json);
  sitePackages = "opt/venv/lib/python3.10/site-packages";

  # SOURCE_DATE_EPOCH and the config's `created`: the prod image's own creation time,
  # 2026-09-29T09:44:31+02:00 (images/pk3r-b0332226/prod-config.json).
  epoch = 1790667871;

  # ---- ttnn: the two binaries the image `patchelf`ed (they were COPYd in the image stages) ----
  ttnnFixed = pkgs.runCommand "tt-image-ttnn-rpath" { nativeBuildInputs = [ pkgs.patchelf ]; } ''
    T=$out/${sitePackages}/ttnn
    mkdir -p $T/build/lib
    cp ${ttnnBuild}/${sitePackages}/ttnn/_ttnn.cpython-310-x86_64-linux-gnu.so $T/
    cp ${ttnnBuild}/${sitePackages}/ttnn/build/lib/_ttnncpp.so $T/build/lib/
    chmod u+w -R $out
    # Dockerfile.vllm-tt-k2-mr-pk3r, the RUN after the two COPYs
    patchelf --set-rpath '$ORIGIN/build/lib:$ORIGIN/../../build/lib:$ORIGIN' $T/_ttnn.cpython-310-x86_64-linux-gnu.so
    patchelf --set-rpath '$ORIGIN' $T/build/lib/_ttnncpp.so
    patchelf --print-rpath $T/_ttnn.cpython-310-x86_64-linux-gnu.so $T/build/lib/_ttnncpp.so
  '';

  # ---- bin/tt-run: the ttnn wheel's console script, as uv writes it (same template as every other bin/ script) ----
  ttRun = pkgs.runCommand "tt-image-tt-run" { } ''
    mkdir -p $out/opt/venv/bin
    install -m 755 ${./tt-run.script} $out/opt/venv/bin/tt-run
  '';

  # ---- plugin: the egg-info `uv pip install -e .` left in the checkout ----
  pluginEgg = inBase {
    name = "tt-image-plugin-egg-info";
    rootfs = baseRuntime.rootfs;
    workdir = "/w";
    splitTop = [ "opt" ];
    writable."/opt/vllm-tt-plugin" = "${stage3.pluginTree}";
    binds."/bh" = stage3.buildHelpers;
    binds."/opt/venv" = "${stage3.venv}/opt/venv"; # the venv the plugin was installed into (typing_extensions etc.)
    env = {
      PATH = "/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin";
      PYTHONHASHSEED = "0";
      PYTHONDONTWRITEBYTECODE = "1";
      PYTHONPATH = "/bh";
      SOURCE_DATE_EPOCH = toString epoch;
    };
    script = ''
      cd /opt/vllm-tt-plugin
      # setuptools' egg_info command: egg_base defaults to the package root (src/), where the image's checkout has it
      python3 -c "from setuptools import setup; setup()" egg_info
      mkdir -p /out/opt/vllm-tt-plugin/src
      cp -a src/vllm_tt_plugin.egg-info /out/opt/vllm-tt-plugin/src/
      ls -la /out/opt/vllm-tt-plugin/src/vllm_tt_plugin.egg-info
    '';
  };

  # ---- the COPYs into /opt/tt-stack-*: files from the repo, by hash ----
  repoFiles = lib.fileset.toSource {
    root = ../..;
    fileset = lib.fileset.unions [
      ../../patches/tt-metal/0005-qwen36-warm-tensor-cache.patch
      ../../patches/tt-metal/0006-qwen36-lazy-fp8-state-dict.patch
      ../../patches/tt-metal/0008-qwen36-mlp-down-bfloat4.patch
      ../../patches/tt-metal/0011-qwen36-gdn-fused-inplace.patch
      ../../third_party/recovered/tt-metal-overlay-patches/0009-qwen36-nvfp4-compressed-tensors-loader.patch
      ../../third_party/recovered/tt-metal-overlay-patches/0010-qwen36-single-device-lazy-state-dict.patch
      ../../scripts/warm-cache-verify.py
    ];
  };
  stackFiles = pkgs.runCommand "tt-image-stack-files" { } ''
    R=${repoFiles}
    mkdir -p $out/opt/{tt-stack-patches,tt-stack-patches-overlay,tt-stack-patches-3c,tt-stack-scripts}
    for f in 0005-qwen36-warm-tensor-cache 0006-qwen36-lazy-fp8-state-dict; do
      install -m 644 $R/patches/tt-metal/$f.patch $out/opt/tt-stack-patches/
    done
    install -m 644 $R/patches/tt-metal/0008-qwen36-mlp-down-bfloat4.patch $out/opt/tt-stack-patches-overlay/
    for f in 0009-qwen36-nvfp4-compressed-tensors-loader 0010-qwen36-single-device-lazy-state-dict; do
      install -m 644 $R/third_party/recovered/tt-metal-overlay-patches/$f.patch $out/opt/tt-stack-patches-overlay/
    done
    install -m 644 $R/patches/tt-metal/0011-qwen36-gdn-fused-inplace.patch $out/opt/tt-stack-patches-3c/
    install -m 755 $R/scripts/warm-cache-verify.py $out/opt/tt-stack-scripts/
  '';

  # ---- `pip install uv` (system pip, uv 0.12.9 from the pinned PyPI wheel): /usr/local/bin/{uv,uvx} and the
  # dist-packages tree pip writes (files from the wheel, INSTALLER, REQUESTED, RECORD with the .pyc listed hash-less) ----
  uvWheel = pkgs.fetchurl {
    name = venvLock.uv.file;
    inherit (venvLock.uv) url sha256;
  };
  uvTree = pkgs.runCommand "tt-image-uv-pip" { nativeBuildInputs = [ pkgs.unzip pkgs.python3 ]; } ''
    V=${venvLock.uv.version}
    D=$out/usr/local/lib/python3.10/dist-packages
    mkdir -p $D $out/usr/local/bin
    unzip -q ${uvWheel} -d w
    install -m 755 w/uv-$V.data/scripts/uv w/uv-$V.data/scripts/uvx $out/usr/local/bin/
    cp -r w/uv w/uv-$V.dist-info $D/
    chmod -R u+w $D; rm $D/uv-$V.dist-info/RECORD
    printf 'pip\n' > $D/uv-$V.dist-info/INSTALLER
    : > $D/uv-$V.dist-info/REQUESTED
    chmod -R a+rX,u+w,go-w $D
    python3 - $D $out/usr/local/bin uv-$V.dist-info <<'PY'
    import base64, hashlib, os, sys
    D, B, di = sys.argv[1:]
    rows = []
    def h(p):
        b = open(p, "rb").read()
        return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(b).digest()).rstrip(b"=").decode(), len(b)
    for dp, dn, fn in os.walk(D):
        for n in fn:
            p = os.path.join(dp, n); rel = os.path.relpath(p, D)
            if rel == di + "/RECORD": continue
            d, s = h(p); rows.append("%s,%s,%d" % (rel, d, s))
            if rel.endswith(".py"):  # pip byte-compiles; the .pyc are listed without a hash
                q = os.path.dirname(rel); b = os.path.basename(rel)[:-3]
                rows.append("%s,," % os.path.join(q, "__pycache__", b + ".cpython-310.pyc"))
    for s in ("uv", "uvx"):
        d, n = h(os.path.join(B, s)); rows.append("../../../bin/%s,%s,%d" % (s, d, n))
    rows.append(di + "/RECORD,,")
    open(os.path.join(D, di, "RECORD"), "w", newline="").write("".join(r + "\r\n" for r in sorted(rows)))  # pip writes csv, CRLF
    PY
  '';

  # ---- `apt-get install patchelf` (Ubuntu jammy patchelf 0.14.3-1): the files the base's dpkg excludes
  # (man pages, README) are dropped as dpkg's path-exclude did; /var/lib/dpkg/info/patchelf.{list,md5sums} ----
  patchelfDeb = pkgs.fetchurl {
    url = "http://archive.ubuntu.com/ubuntu/pool/universe/p/patchelf/patchelf_0.14.3-1_amd64.deb";
    sha256 = "357b874f4490c657195dcd5b8f3ec5b8bcd32710eb008347af972ad9002cf7a4";
  };
  patchelfTree = pkgs.runCommand "tt-image-patchelf-deb" { nativeBuildInputs = [ pkgs.dpkg pkgs.python3 ]; } ''
    mkdir all ctl $out
    dpkg-deb -x ${patchelfDeb} all
    dpkg-deb -e ${patchelfDeb} ctl
    mkdir -p $out/usr/bin $out/usr/share/doc/patchelf $out/var/lib/dpkg/info
    install -m 755 all/usr/bin/patchelf $out/usr/bin/
    install -m 644 all/usr/share/doc/patchelf/{changelog.Debian.gz,copyright} $out/usr/share/doc/patchelf/
    # dpkg's .list: every path of the deb, '/.' first
    (echo '/.'; (cd all && find . -mindepth 1 | LC_ALL=C sort | sed 's#^\.##')) > $out/var/lib/dpkg/info/patchelf.list
    install -m 644 ctl/md5sums $out/var/lib/dpkg/info/patchelf.md5sums
    chmod 644 $out/var/lib/dpkg/info/patchelf.list
  '';

  layerSpecs = [
    {
      name = "venv";
      createdBy = "nix: /opt/venv = stage 3 venv + stage 2 ttnn (rpath patched) + bin/tt-run";
      managed = [ "/opt/venv" ];
      mounts = [
        {
          src = "${stage3.venv}/opt/venv";
          dest = "/opt/venv";
        }
        {
          src = "${ttnnBuild}/opt/venv";
          dest = "/opt/venv";
        }
        {
          src = "${ttnnFixed}/opt/venv";
          dest = "/opt/venv";
        }
        {
          src = "${ttRun}/opt/venv";
          dest = "/opt/venv";
        }
      ];
      # file modes: the prod layers' own (image-dir-meta.json file_default / file_exceptions): the two ttnn .so are
      # 0777 in the image's tar (flatten.py's manifest shows 0755: it drops group/other write), metal files are 0664/0775
    }
    {
      name = "metal";
      createdBy = "nix: /opt/tt-metal-src = stage 1 metal tree";
      mounts = [
        {
          src = "${src}/metal";
          dest = "/opt/tt-metal-src";
        }
      ];
    }
    {
      name = "plugin";
      createdBy = "nix: /opt/vllm-tt-plugin = stage 1 plugin tree + egg-info";
      mounts = [
        {
          src = "${src}/plugin";
          dest = "/opt/vllm-tt-plugin";
        }
        {
          src = "${pluginEgg}/opt/vllm-tt-plugin";
          dest = "/opt/vllm-tt-plugin";
        }
      ];
    }
    {
      name = "extras";
      createdBy = "nix: /opt/tt-stack-*, uv 0.12.9 (pip), patchelf 0.14.3 (apt)";
      mounts = [
        {
          src = "${stackFiles}/opt";
          dest = "/opt";
        }
        {
          src = "${uvTree}";
          dest = "";
        }
        {
          src = "${patchelfTree}";
          dest = "";
        }
      ];
    }
  ];

  mkSpec =
    { tag, layers }:
    pkgs.writeText "tt-image-spec.json" (
      builtins.toJSON {
        inherit epoch tag layers;
        prodConfig = "${../../images/pk3r-b0332226/prod-config.json}";
        dirMeta = "${../../images/pk3r-b0332226/image-dir-meta.json}";
        baseRootfs = "${baseRuntime.rootfs}";
        baseHistoryEntries = 40;
        baseLayers = map (b: { blob = "${b}"; }) baseRuntime.orderedLayers;
      }
    );
  mkImage =
    {
      name,
      tag,
      layers,
    }:
    let
      spec = mkSpec { inherit tag layers; };
    in
    pkgs.runCommand name {
      nativeBuildInputs = [
        pkgs.python3
        pkgs.zstd
      ];
      passthru = { inherit spec ttnnFixed ttRun pluginEgg stackFiles uvTree patchelfTree; };
    } ''
      python3 -I ${./mkimage.py} ${spec} $out
    '';

  spec = mkSpec {
    tag = "vllm-tt:k2-mr-pk3r-nix";
    layers = layerSpecs;
  };
  image = mkImage {
    name = "vllm-tt-k2-mr-pk3r-nix-image";
    tag = "vllm-tt:k2-mr-pk3r-nix";
    layers = layerSpecs;
  };

  # Stage 2b: the image above plus one layer: the 48 files of the production ttnn-incr overlay (overlay.nix, built from
  # source) at their target paths. Replaces the 47 store-overlay bind mounts of the arm (STAGE2B.md). The layer is
  # written by the same code as the others, so file modes and directory owners come from the same prod tables
  # (image-dir-meta.json): an overlay file at a path the image already has gets the mode the image has for it.
  overlay = (import ./overlay.nix { inherit pkgs srcHash; }).overlay;
  prodTag = "vllm-tt:k2-mr-pk3r-nixfull";
  prodLayers = layerSpecs ++ [
    {
      name = "overlay";
      createdBy = "nix: production ttnn-incr overlay (pk3r-s5: patches 0034-0063 + 0033), built from source (overlay.nix)";
      mounts = [
        {
          src = "${overlay}/files";
          dest = "";
        }
      ];
    }
  ];
  image-prod = mkImage {
    name = "vllm-tt-k2-mr-pk3r-nixfull-image";
    tag = prodTag;
    layers = prodLayers;
  };

  # The published image: image-prod plus one layer with the 143 source files that the production serving
  # unit bind-mounts read-only over the image (serve/files.json: Qwen model code, vLLM plugin files,
  # probe kernels, the MTP draft-vocab ranking). With this layer the image runs the measured
  # configuration with no file mounts; only devices, hugepages, model weights and caches are mounted.
  serveList = builtins.fromJSON (builtins.readFile ../../serve/files.json);
  serveFiles = pkgs.runCommand "tt-serve-files" { } (
    lib.concatMapStrings (f: ''
      install -D -m 644 ${builtins.path { path = ../.. + "/${f.src}"; name = baseNameOf f.src; }} $out${f.dst}
    '') serveList
  );
  serveTag = "vllm-tt:k2-mr-pk3r-serve";
  image-serve = mkImage {
    name = "vllm-tt-k2-mr-pk3r-serve-image";
    tag = serveTag;
    layers = prodLayers ++ [
      {
        name = "serve";
        createdBy = "nix: production serving files (serve/files.json), formerly read-only bind mounts";
        mounts = [
          {
            src = "${serveFiles}";
            dest = "";
          }
        ];
      }
    ];
  };
in
{
  inherit
    image
    image-prod
    image-serve
    serveFiles
    overlay
    spec
    ttnnFixed
    ttRun
    pluginEgg
    stackFiles
    uvTree
    patchelfTree
    ;
}
