# Stage 2: build tt-metal/ttnn once, cleanly, inside the digest-pinned Ubuntu dev base.
#
#   nix build -f nix/image/stage2.nix build --max-jobs 1 --cores 12 --option sandbox true
#   nix build -f nix/image/stage2.nix gate-import        # gate 3c, release base
#
# Not wired into flake.nix yet (stage 3 decides how images consume it). See STAGE2.md.
{
  pkgs ? import (builtins.fetchTree {
    type = "git";
    url = "https://github.com/NixOS/nixpkgs";
    rev = "0e251e24a4f24e036a084b6b4b2d2491af4167f4";
    narHash = "sha256-yNJd40f11EzXBjSByCB7IPpeFFAdeoSKKM67dGkfFoU=";
  }) { system = "x86_64-linux"; },
  # NAR hash of the stage-1 trees (src.nix). Update with: nix build -f nix/image/stage2.nix src
  srcHash ? "sha256-KiCrP43+jeMr2jvqr5YPP80AtebLMJlEHx+aUg18DzQ=",
}:
let
  inherit (pkgs) lib;
  base = pkgs.callPackage ./base.nix { };
  baseRuntime = pkgs.callPackage ./base.nix { layersLock = ./base-layers-runtime.json; };
  inBase = pkgs.callPackage ./in-base.nix { };
  src = pkgs.callPackage ./src.nix { outputHash = srcHash; };
  builderTree = "${src}/builder";
  deps = pkgs.callPackage ./deps.nix { patchDir = "${builderTree}/third_party"; };
  pydeps = pkgs.callPackage ./pydeps.nix { };

  # patches/tt-metal/0025b: the image applies it to the installed venv python (Dockerfile.vllm-tt-k2-mr-pk,
  # `patch -p2 --fuzz=0` in site-packages); it is in no stage-1 tree because it never touched the
  # source overlay. Applied here to the copy of ttnn/ttnn that goes into the wheel (same bytes, -p1).
  patch0025b = builtins.path {
    path = ../../patches/tt-metal/0025b-ttnn-py-chunk-gdn-program-configs.patch;
    name = "0025b-ttnn-py-chunk-gdn-program-configs.patch";
    recursive = false;
    sha256 = "de52a6656c0345d22e1c05ed0339117eba1a914d9fcec83cf3a56e4e82ff2732";
  };

  lock = builtins.fromJSON (builtins.readFile ../../images/pk3r-b0332226/sources.lock.json);
  # Same instant as the A-op graft commit (sources.lock.json .graft.timestamp). Used for every
  # time-dependent step: git commit dates, SOURCE_DATE_EPOCH.
  epoch = toString lock.graft.timestamp;
  forkShort = builtins.substring 0 8 lock.fork.commit;
  # docker/Dockerfile.vllm-tt-src: ENV SETUPTOOLS_SCM_PRETEND_VERSION (kept in step with the dist-info
  # name in the image manifest: ttnn-0.79.0.dev20260903+cfx.g3b31bad4.dist-info).
  wheelVersion = "0.79.0.dev20260903+cfx.g${forkShort}";

  # The dev base's own ENV (image config sha256:3915e902...), which the Dockerfile inherited.
  devEnv = {
    PATH = "/opt/venv/bin:/opt/openmpi-v5.0.7-ulfm/bin:/usr/local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin";
    LD_LIBRARY_PATH = "/opt/openmpi-v5.0.7-ulfm/lib";
    CPATH = "/opt/openmpi-v5.0.7-ulfm/include";
    PKG_CONFIG_PATH = "/opt/openmpi-v5.0.7-ulfm/lib/pkgconfig";
    VIRTUAL_ENV = "/opt/venv";
    UV_PYTHON_INSTALL_DIR = "/usr/local/share/uv";
  };

  # tt_metal/hw/CMakeLists.txt calls the SFPI GCC by the absolute path ${SFPI_BASE}/sfpi/compiler/bin/
  # riscv-tt-elf-g++ (no env var or PATH hook), and compiles runtime/hw/lib/*.o with -flto=auto. GCC
  # names LTO sections with a random id unless -frandom-seed is given, so two builds differ. The
  # wrapper is bind-mounted over that path inside the build sandbox only (the tree and the base image
  # are untouched) and adds a per-output seed (the -o argument, minus the `.<n>_<pid>` temp suffix the JIT
  # firmware build puts on its object names). It execs the hardlinked sibling riscv-tt-elf-c++ (same
  # inode, same directory, so GCC's prefix lookup is unchanged), with argv[0] kept as the g++ path:
  # tt-metal hashes the first line of `g++ --version` into its JIT build key (jit_build/build.cpp), and
  # that line carries the driver name, so run as `c++` the pre-compiled firmware dir name would change.
  sfpiBin = "/opt/tenstorrent/sfpi/compiler/bin";
  sfpiGpp = pkgs.writeTextFile {
    name = "riscv-tt-elf-g++-seeded";
    executable = true;
    text = ''
      #!/bin/bash
      args=("$@"); seed=
      for ((i = 0; i < $#; i++)); do
        if [ "''${args[i]}" = "-o" ] && [ $((i + 1)) -lt $# ]; then seed=''${args[i+1]}; fi
      done
      # the JIT firmware build writes brisc.<hash>_<pid>.o and renames it afterwards; the seed lands in
      # DW_AT_producer, so the pid part must not reach it (it differs between builds)
      if [[ $seed =~ ^(.*)\.[0-9]+_[0-9]+(\.[A-Za-z]+)$ ]]; then seed=''${BASH_REMATCH[1]}''${BASH_REMATCH[2]}; fi
      # An LTO link has lto-wrapper compile the partition itself, under a mkstemp name
      # (/tmp/ccXXXXXX.ltrans0.ltrans.o) that is also its -frandom-seed and lands in DW_AT_producer.
      # -save-temps=obj with -dumpdir makes those names derive from the (pid-stripped) output name;
      # the leftovers are removed after the link so nothing extra reaches the output directory.
      comp=; for a in "$@"; do [ "$a" = "-c" ] && comp=1; done
      if [ -n "$seed" ] && [ -z "$comp" ]; then
        (exec -a ${sfpiBin}/riscv-tt-elf-g++ ${sfpiBin}/riscv-tt-elf-c++ "$@" "-frandom-seed=$seed" -save-temps=obj -dumpdir "$seed.")
        rc=$?
        rm -f -- "$seed".ltrans* "$seed".res "$seed".wpa.args.*
        exit $rc
      fi
      if [ -n "$seed" ]; then exec -a ${sfpiBin}/riscv-tt-elf-g++ ${sfpiBin}/riscv-tt-elf-c++ "$@" "-frandom-seed=$seed"; fi
      exec -a ${sfpiBin}/riscv-tt-elf-g++ ${sfpiBin}/riscv-tt-elf-c++ "$@"
    '';
  };

  sitePackages = "opt/venv/lib/python3.10/site-packages";
in
rec {
  inherit
    base
    baseRuntime
    src
    deps
    pydeps
    ;
  inherit (base) rootfs;
  inherit
    builderTree
    sitePackages
    devEnv
    wheelVersion
    ;

  # One clean build of the final tree, laid out as the image has it:
  #   $out/opt/venv/lib/python3.10/site-packages/{ttnn,ttnn-<ver>.dist-info,tt_lib,tracy,triage}
  #   $out/dist/ttnn-<ver>-cp310-cp310-linux_x86_64.whl   (what `pip wheel` produced)
  #   $out/build-info/                                       version.hpp, CMakeCache.txt, tool versions
  # Nothing time- or host-dependent is written into $out (logs go to stderr / `nix log`).
  #
  # `mkBuild` is the whole recipe as a function of the tree and the commit message, so stage 2b
  # (overlay.nix) builds a further-patched tree with the very same base, flags and wrapper.
  # `build` below is mkBuild with its defaults: its derivation did not change when this was factored out.
  mkBuild =
    {
      name,
      tree ? builderTree,
      graftMsg ? "graft: A-op, K-ops, patches 0024-0033",
    }:
    inBase {
    inherit name;
    inherit (base) rootfs;
    # CPM keys the cache dir of every PATCHES package on the absolute patch path: the tree must be
    # at /w/src (SPIKE.md finding 3). The same /w is what -ffile-prefix-map removes below.
    workdir = "/w";
    requiredSystemFeatures = [ "big-parallel" ];
    binds = {
      "/metal" = tree;
      "/cpm-ro" = deps.cpmCache;
      "/pydeps" = pydeps;
      "/p0025b.patch" = patch0025b;
      "${sfpiBin}/riscv-tt-elf-g++" = sfpiGpp;
      "/sub/umd" = deps.submodules.umd;
      "/sub/tracy" = deps.submodules.tracy;
      "/sub/tt-cluster-descriptors" = deps.submodules.tt-cluster-descriptors;
    };
    env = devEnv // {
      CXX = "clang++-20";
      CC = "clang-20";
      CPM_SOURCE_CACHE = "/w/cpmcache";
      GIT_CONFIG_GLOBAL = "/w/gitconfig";
      # reproducibility knobs (task 2). cmake seeds CMAKE_C_FLAGS / CMAKE_CXX_FLAGS from these on the
      # first configure, so the flags reach every compile, including CPM sub-builds.
      CFLAGS = "-ffile-prefix-map=/w=.";
      CXXFLAGS = "-ffile-prefix-map=/w=.";
      # mold links with all cores by default; with several threads the order of the undefined
      # Python symbols in _ttnn.so's .dynstr varied between two identical builds (SPIKE.md risk 2,
      # measured in STAGE2.md gate 3d). cmake seeds the linker flags from LDFLAGS on first configure,
      # and its compiler check links with them before the project selects mold, hence -fuse-ld here
      # (GNU ld rejects --threads).
      LDFLAGS = "-fuse-ld=mold -Wl,--threads=1";
      SOURCE_DATE_EPOCH = epoch;
      PYTHONHASHSEED = "0";
      CCACHE_DISABLE = "1";
      SETUPTOOLS_SCM_PRETEND_VERSION = wheelVersion;
      PYTHONPATH = "/pydeps";
      # setup.py's cibuildwheel branch: the cmake flags docker/Dockerfile.vllm-tt-src used.
      CIBUILDWHEEL = "1";
      PYTHONDONTWRITEBYTECODE = "1";
    };
    script = ''
      export CMAKE_BUILD_PARALLEL_LEVEL="$NIX_BUILD_CORES"
      t0=$(date +%s)
      # peak RSS: sum over all guest processes, sampled every 20 s (upper bound: shared pages count twice)
      ( peak=0; while sleep 20; do
          cur=$(ps -eo rss= | awk '{s+=$1} END{print s+0}'); [ "$cur" -gt "$peak" ] && peak=$cur
          echo "$peak" > /w/peak-rss-kb
        done ) &

      cp -r /metal /w/src && chmod -R u+w /w/src
      for s in umd:tt_metal/third_party/umd tracy:tt_metal/third_party/tracy \
               tt-cluster-descriptors:tt_metal/third_party/tt-cluster-descriptors; do
        rm -rf /w/src/''${s#*:}; cp -r /sub/''${s%%:*} /w/src/''${s#*:}; chmod -R u+w /w/src/''${s#*:}
      done
      cp -r /cpm-ro /w/cpmcache && chmod -R u+w /w/cpmcache

      (cd /w/src && patch -p1 --fuzz=0 --forward < /p0025b.patch)

      # version.cmake wants `git describe --abbrev=10 --first-parent`. The tree is a `git archive`.
      # The image's libs carry "0.0-alpha0+1.b9bb582510+m" (tag 0.0-alpha0, one commit ahead,
      # dirty): reproduce the shape - an annotated tag one commit behind HEAD - with the graft
      # time. The commit id differs from b9bb5825 by construction (see STAGE2.md).
      printf '[user]\n  email = build@tt-stack\n  name = tt-stack\n[safe]\n  directory = *\n' > /w/gitconfig
      cd /w/src && git init -q . && git config core.abbrev 10
      export GIT_AUTHOR_DATE="${epoch} +0000" GIT_COMMITTER_DATE="${epoch} +0000"
      git commit -q --allow-empty -m "fork base"
      git tag -a -m v0.0-alpha0 v0.0-alpha0
      git add -A >/dev/null && git commit -q -m "${graftMsg}"
      git describe --abbrev=10 --first-parent --dirty=-dirty
      unset GIT_AUTHOR_DATE GIT_COMMITTER_DATE

      python3 -m build --wheel --no-isolation --skip-dependency-check --outdir /w/dist /w/src
      t1=$(date +%s)

      mkdir -p /out/dist /out/${sitePackages} /out/build-info
      cp /w/dist/ttnn-*.whl /out/dist/
      python3 - <<'PY'
      import glob, os, zipfile
      whl = glob.glob("/out/dist/ttnn-*.whl")[0]
      dest = "/out/${sitePackages}"
      with zipfile.ZipFile(whl) as z:
          for i in z.infolist():
              p = z.extract(i, dest)
              mode = (i.external_attr >> 16) & 0o777
              if not i.is_dir():
                  os.chmod(p, 0o755 if mode & 0o111 else 0o644)
      PY
      cp /w/b/CMakeCache.txt /out/build-info/ 2>/dev/null || cp /w/src/build_Release/CMakeCache.txt /out/build-info/
      cp /w/src/build_Release/generated/tt_metal/impl/version.hpp /out/build-info/
      { clang++-20 --version | head -1; cmake --version | head -1; ld.mold --version; python3 --version; \
        python3 -m pip --version 2>&1 | head -1 || true; } > /out/build-info/tools.txt 2>&1 || true
      echo "BUILD_SECONDS=$((t1-t0)) PEAK_RSS_KB=$(cat /w/peak-rss-kb 2>/dev/null)" >&2
    '';
  };

  build = mkBuild { name = "ttnn-wheel-${wheelVersion}"; };

  # Checks for the wrapper (sibling-prefix equivalence), run in the dev base.
  wrapper-probe = inBase {
    name = "ttnn-sfpi-wrapper-probe";
    inherit (base) rootfs;
    binds."${sfpiBin}/riscv-tt-elf-g++" = sfpiGpp;
    script = ''
      B=${sfpiBin}
      echo "--version first line via wrapper: $($B/riscv-tt-elf-g++ --version | head -1)"
      echo "--version first line, real c++:   $($B/riscv-tt-elf-c++ --version | head -1)"
      echo "g++ prog cc1plus (wrapper):  $($B/riscv-tt-elf-g++ -print-prog-name=cc1plus)"
      echo "c++ prog cc1plus (real):     $($B/riscv-tt-elf-c++ -print-prog-name=cc1plus)"
      echo "gcc prog cc1plus:            $($B/riscv-tt-elf-gcc -print-prog-name=cc1plus)"
      cd /build; echo 'int f(int x){return x+1;}' > t.cpp
      $B/riscv-tt-elf-c++ -mcpu=tt-bh -Os -flto=auto -c -v -o real.o t.cpp 2> real.v
      $B/riscv-tt-elf-g++ -mcpu=tt-bh -Os -flto=auto -c -v -o wrap.o t.cpp 2> wrap.v
      # the wrapper adds exactly -frandom-seed=<-o arg>; everything else in -v must match
      sed -E 's/ -frandom-seed=[^ ]*//g; s/real\.o/OUT.o/g; s/wrap\.o/OUT.o/g; s#/tmp/cc[A-Za-z0-9]+#TMP#g' real.v > real.n
      sed -E 's/ -frandom-seed=[^ ]*//g; s/real\.o/OUT.o/g; s/wrap\.o/OUT.o/g; s#/tmp/cc[A-Za-z0-9]+#TMP#g' wrap.v > wrap.n
      diff real.n wrap.n && echo "v-output identical apart from -frandom-seed and temp names"
      grep -c frandom-seed wrap.v real.v || true
      mkdir x y; cp t.cpp x/; cp t.cpp y/
      (cd x && $B/riscv-tt-elf-g++ -mcpu=tt-bh -Os -flto=auto -c -o o.o t.cpp)
      (cd y && $B/riscv-tt-elf-g++ -mcpu=tt-bh -Os -flto=auto -c -o o.o t.cpp)
      cmp x/o.o y/o.o && echo "same -o argument, other cwd => identical objects" || echo "other cwd => objects differ (the build always compiles from one cwd with absolute -o)"
      (cd x && cp o.o o1.o && $B/riscv-tt-elf-g++ -mcpu=tt-bh -Os -flto=auto -c -o o.o t.cpp && cmp o.o o1.o && echo "same dir twice => identical")
      (cd y && $B/riscv-tt-elf-g++ -mcpu=tt-bh -Os -flto=auto -c -o p.o t.cpp)
      cmp x/o.o y/p.o >/dev/null && echo "UNEXPECTED" || echo "different -o argument => different objects"
      $B/riscv-tt-elf-c++ -mcpu=tt-bh -Os -flto=auto -c -o o.o t.cpp; (cd x; $B/riscv-tt-elf-c++ -mcpu=tt-bh -Os -flto=auto -c -o e.o t.cpp; cd ..; mv x/e.o d.o)
      cmp d.o o.o >/dev/null && echo "UNSEEDED builds identical (no evidence)" || echo "unseeded builds differ (the problem)"
      echo ok > /out/ok
    '';
  };

  # Gate 3c: import in the RELEASE base (the image's runtime base), new tree first on the path,
  # no device, every symbol bound at load time.
  gate-import = inBase {
    name = "ttnn-gate-import";
    rootfs = baseRuntime.rootfs;
    workdir = "/w";
    binds."/ttnn" = build;
    env = {
      PATH = devEnv.PATH;
      LD_LIBRARY_PATH = devEnv.LD_LIBRARY_PATH;
      VIRTUAL_ENV = "/opt/venv";
      PYTHONPATH = "/ttnn/${sitePackages}";
      LD_BIND_NOW = "1";
      PYTHONDONTWRITEBYTECODE = "1";
    };
    script = ''
      set -x
      python3.10 -c 'import ttnn; print(ttnn.__file__)' 2>&1 | tee /out/import.log
      python3.10 -c 'import importlib.metadata as m; print("ttnn", m.version("ttnn"))' 2>&1 | tee -a /out/import.log
      python3.10 -c '
import ttnn
for n in ("decode_gated_delta_rule", "decode_gated_delta_rule_packed", "gdn_decode_conv_gates", "gdn_decode_norm_gate", "attn_decode_prep", "chunk_gated_delta_rule"):
    assert getattr(ttnn.transformer, n, None) is not None, n
    print("ttnn.transformer." + n + ": present")
assert "DRAM channel-chunk path" in ttnn.conv2d.__doc__
print("conv2d docstring: fork build")
' 2>&1 | grep -v -e "DEBUG" -e "^Config{" | tee -a /out/import.log
    '';
  };
}
