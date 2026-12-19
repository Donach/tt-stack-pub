# Stage 2b: the production "ttnn-incr" overlay, built from source.
#
#   nix build -f nix/image/overlay.nix overlay  --max-jobs 1 --cores 12 --option sandbox true
#   nix build -f nix/image/overlay.nix manifest                # ttnn-incr manifest JSON, store paths = this build
#   nix build -f nix/image/overlay.nix gate-import             # gate 2b.c
#
# What production mounts over the image (bench/overlays/pk3r+...+0063.json) was built by an incremental ninja in a
# hand-kept tree and added to the store as opaque blobs. Here the same file set comes from source:
#
#   builder tree (stage 2: fork + A-op + K-ops + register_k_ops + patches 0024..0033)
#     + the manifest's patches that builder lacks (0034..0063, in manifest order, patch -p1 --fuzz=0)
#     -> stage 2's recipe (stage2.nix mkBuild: same base, flags, SFPI wrapper) -> _ttnn.so, _ttnncpp.so
#     + the JIT kernel / header sources the patches touch, taken from the patched tree
#
# Provenance of the patch state is in STAGE2B.md. The patch list, names and sha256 come from the overlay manifest
# itself; `alreadyInBuilder` lists the manifest patches builder already carries (checked in the build: reverse
# dry-run must succeed, so a wrong claim fails the build).
{
  pkgs ? import (builtins.fetchTree {
    type = "git";
    url = "https://github.com/NixOS/nixpkgs";
    rev = "0e251e24a4f24e036a084b6b4b2d2491af4167f4";
    narHash = "sha256-yNJd40f11EzXBjSByCB7IPpeFFAdeoSKKM67dGkfFoU=";
  }) { system = "x86_64-linux"; },
  srcHash ? "sha256-KiCrP43+jeMr2jvqr5YPP80AtebLMJlEHx+aUg18DzQ=",
  manifestFile ? ../../bench/overlays/pk3r+0033+0034+0035+0040+0041+0048+0049+0056+0057+0058+0059+0063.json,
  # Patches applied after the manifest's, in order: [ { name = "0065-....patch"; sha256 = "<hex>"; } ].
  # Builds a lever overlay on top of production from source (pinned nix; no hand-kept build tree).
  extraPatches ? [ ],
}:
let
  inherit (pkgs) lib;
  stage2 = import ./stage2.nix { inherit pkgs srcHash; };
  venv3 = import ./venv.nix { inherit pkgs srcHash; };
  inherit (stage2) builderTree sitePackages devEnv;
  baseRuntime = pkgs.callPackage ./base.nix { layersLock = ./base-layers-runtime.json; };
  inBaseRw = pkgs.callPackage ./in-base-rw.nix { };

  ref = builtins.fromJSON (builtins.readFile manifestFile);

  alreadyInBuilder = [ "0033-sdpa-decode-v-on-writer-noc.patch" ];

  patchPath =
    p:
    builtins.path {
      path = ../../patches/tt-metal + "/${p.name}";
      inherit (p) name;
      recursive = false;
      inherit (p) sha256;
    };
  allPatches = ref.patches ++ extraPatches;
  patches = map (p: p // { path = patchPath p; inBuilder = lib.elem p.name alreadyInBuilder; }) allPatches;
  toApply = lib.filter (p: !p.inBuilder) patches;
  already = lib.filter (p: p.inBuilder) patches;

  # builder + the patches it lacks. A plain derivation: the tree is a function of its inputs only.
  patchedTree =
    pkgs.runCommand "tt-metal-builder-pk3r-s5"
      {
        nativeBuildInputs = [ pkgs.gnupatch ];
      }
      ''
        cp -r ${builderTree} $out
        chmod -R u+w $out
        cd $out
        ${lib.concatMapStringsSep "\n" (
          p: "patch -p1 --fuzz=0 --reverse --dry-run -s < ${p.path} >/dev/null && echo 'already in builder: ${p.name}'"
        ) already}
        ${lib.concatMapStringsSep "\n" (p: ''
          echo "applying ${p.name}"
          patch -p1 --fuzz=0 --forward < ${p.path}
        '') toApply}
      '';

  wheel = stage2.mkBuild {
    name = "ttnn-wheel-pk3r-s5-${stage2.wheelVersion}";
    tree = patchedTree;
    graftMsg = "graft: A-op, K-ops, patches 0024-0033, overlay patches ${lib.concatMapStringsSep "," (p: builtins.substring 0 4 p.name) toApply}";
  };

  # ttnn_incr.py's file selection, verbatim rules (tools/ttnn-incr/ttnn_incr.py: JIT_RE, so_outputs, cmd_package).
  selectPy = pkgs.writeText "select-overlay.py" ''
    import hashlib, json, os, re, shutil, subprocess, sys

    tree, wheel, out, patch_list = sys.argv[1:5]
    TTNN = "/${sitePackages}/ttnn"
    JIT_ROOT = "/opt/tt-metal-src"
    JIT_RE = re.compile(r"(^|/)kernels[^/]*/|^tt_metal/hw/|^tt_metal/include/|^tt_metal/third_party/tt_llk/|^tt_metal/tt-llk/"
                        r"|^ttnn/cpp/ttnn/kernel/|^ttnn/cpp/ttnn/deprecated/tt_dnn/kernels/")
    SO = [("ttnn/_ttnncpp.so", TTNN + "/build/lib/_ttnncpp.so", "build/lib/_ttnncpp.so", "$ORIGIN"),
          ("ttnn/_ttnn.so", TTNN + "/_ttnn.cpython-310-x86_64-linux-gnu.so", "_ttnn.cpython-310-x86_64-linux-gnu.so",
           "$ORIGIN/build/lib:$ORIGIN/../../build/lib:$ORIGIN")]

    def patch_files(data):
        r = []
        for ln in data.decode(errors="replace").splitlines():
            if ln.startswith("+++ ") and not ln.startswith("+++ /dev/null"):
                p = ln[4:].split("\t")[0].strip()
                r.append(p[2:] if p.startswith("b/") else p)
        return r

    pl = json.load(open(patch_list))
    files = [(p["name"], patch_files(open(p["path"], "rb").read())) for p in pl]
    # a patch touching non-JIT tt_metal/ sources would put libtt_metal.so in the overlay (touches_tt_metal_host)
    host = [f for _, fs in files for f in fs if f.startswith("tt_metal/") and not JIT_RE.search(f)]
    if host:
        sys.exit("a patch changes libtt_metal.so inputs, ttnn-incr would overlay it too (not implemented here): %s" % host)
    jit = sorted({f for _, fs in files for f in fs if JIT_RE.search(f)})
    items = [{"dst": d, "src": "wheel:" + w, "rpath": r, "kind": "so"} for _, d, w, r in SO]
    items += [{"dst": JIT_ROOT + "/" + f, "src": "tree:" + f, "kind": "jit"} for f in jit]
    items += [{"dst": TTNN + "/" + f, "src": "tree:" + f, "kind": "jit"} for f in jit
              if f.startswith(("ttnn/cpp/", "tt_metal/")) and f.endswith((".hpp", ".h"))]

    res = []
    for it in items:
        kind, rel = it["src"].split(":", 1)
        s = os.path.join(wheel if kind == "wheel" else tree, "${sitePackages}/ttnn/" + rel if kind == "wheel" else rel)
        d = out + "/files" + it["dst"]
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copyfile(s, d)
        if it["kind"] == "so":
            subprocess.check_call(["patchelf", "--set-rpath", it["rpath"], d])
            os.chmod(d, 0o755)
        else:
            os.chmod(d, 0o644)
        data = open(d, "rb").read()
        res.append({"dst": it["dst"], "rel": "files" + it["dst"], "sha256": hashlib.sha256(data).hexdigest(),
                    "bytes": len(data), "kind": it["kind"], "src": rel if kind == "tree" else "build_Release/" + rel})
    # the wheel carries its own copy of the JIT sources it ships; where it has one it must equal the patched tree's
    n = bad = 0
    for it in items:
        if it["kind"] == "jit" and it["dst"].startswith(TTNN + "/"):
            w = os.path.join(wheel, it["dst"][1:])
            n += 1
            if not os.path.exists(w) or open(w, "rb").read() != open(out + "/files" + it["dst"], "rb").read():
                bad += 1
                print("wheel copy differs or missing:", it["dst"], file=sys.stderr)
    print("wheel-crosscheck: %d site-packages JIT copies, %d differ or missing" % (n, bad), file=sys.stderr)
    json.dump(res, open(out + "/files.json", "w"), indent=1)
    open(out + "/files.json", "a").write("\n")
  '';

  patchList = pkgs.writeText "patch-list.json" (
    builtins.toJSON (map (p: { inherit (p) name; path = "${p.path}"; }) patches)
  );

  overlay =
    pkgs.runCommand "ttnn-overlay-pk3r-s5"
      {
        nativeBuildInputs = [
          pkgs.python3
          pkgs.patchelf
        ];
      }
      ''
        mkdir $out
        python3 ${selectPy} ${patchedTree} ${wheel} $out ${patchList}
      '';

  # ttnn-incr manifest format (kind/schema/tree/config/patches/files[dst,store,sha256,bytes,kind,src]); `store` is the
  # file inside the overlay output, so one store path replaces the 48 `nix store add` blobs. A separate derivation
  # because a manifest naming its own output's paths cannot live in that output.
  manifest =
    pkgs.runCommand "ttnn-overlay-pk3r-s5-manifest.json"
      {
        nativeBuildInputs = [ pkgs.python3 ];
      }
      ''
        python3 - ${overlay} ${manifestFile} $out <<'PY'
        import json, sys
        ov, ref, out = sys.argv[1:4]
        r = json.load(open(ref))
        files = [{"dst": f["dst"], "store": ov + "/" + f["rel"], "sha256": f["sha256"], "bytes": f["bytes"],
                  "kind": f["kind"], "src": f["src"]} for f in json.load(open(ov + "/files.json"))]
        m = {"kind": "ttnn-incr-manifest", "schema": 1, "tree": r["tree"], "config": r["config"], "build_dir": r["build_dir"],
             "patches": r["patches"] + json.loads(${lib.escapeShellArg (builtins.toJSON (map (p: { inherit (p) name sha256; }) extraPatches))}), "serving_image": r["serving_image"], "serving_image_id": r["serving_image_id"],
             "tree_from": "nix: stage2.nix builder + overlay.nix patches", "build_host": "nix",
             "files": files,
             "note": "built from source by nix/image/overlay.nix; every store path is a file inside one overlay output"}
        json.dump(m, open(out, "w"), indent=1)
        open(out, "a").write("\n")
        PY
      '';

  # the stage-3 venv + stage 2's ttnn, with the overlay's files laid over their site-packages destinations
  withOverlay = pkgs.runCommand "tt-image-venv-with-overlay" { } ''
    mkdir -p $out
    cp -a ${venv3.withTtnn}/venv $out/venv
    chmod -R u+w $out/venv
    # site-packages destinations of the overlay (the /opt/tt-metal-src ones are not part of the venv)
    cp -a --no-preserve=ownership ${overlay}/files/opt/venv/. $out/venv/
  '';

  # Gate 2b.c: import in the release base, stage 3's venv, stage 2's ttnn, the overlay's files on top.
  gate-import = inBaseRw {
    name = "ttnn-overlay-gate-import";
    rootfs = baseRuntime.rootfs;
    workdir = "/w";
    splitTop = [ "opt" ];
    binds = {
      "/opt/venv" = "${withOverlay}/venv";
      "/opt/vllm-tt-plugin" = venv3.pluginTree;
      "/ov" = overlay;
    };
    env = {
      PATH = devEnv.PATH;
      LD_LIBRARY_PATH = devEnv.LD_LIBRARY_PATH;
      VIRTUAL_ENV = "/opt/venv";
      VLLM_PLUGINS = "tt,tt_model_registry";
      HF_HUB_OFFLINE = "1";
      LD_BIND_NOW = "1";
      PYTHONDONTWRITEBYTECODE = "1";
    };
    script = ''
      SP=/opt/venv/lib/python3.10/site-packages/ttnn
      {
      python3 -I -c 'print("isolated python ok")'
      python3 - <<'PY'
      import hashlib, importlib, os, sys
      SP = "/opt/venv/lib/python3.10/site-packages/ttnn"
      ttnn = importlib.import_module("ttnn")
      print("import ttnn:", ttnn.__file__)
      import ttnn._ttnn as m
      print("import ttnn._ttnn:", m.__file__)
      assert ttnn.__file__.startswith(SP + "/")
      for rel in ("build/lib/_ttnncpp.so", "_ttnn.cpython-310-x86_64-linux-gnu.so"):
          a = hashlib.sha256(open(SP + "/" + rel, "rb").read()).hexdigest()
          b = hashlib.sha256(open("/ov/files" + SP + "/" + rel, "rb").read()).hexdigest()
          print("overlay file in use:", rel, "sha256", a[:16], "== overlay" if a == b else "!= overlay")
          assert a == b
      for n in ("decode_gated_delta_rule", "decode_gated_delta_rule_packed", "gdn_decode_conv_gates", "gdn_decode_norm_gate",
                "attn_decode_prep", "chunk_gated_delta_rule"):
          assert getattr(ttnn.transformer, n, None) is not None, n
          print("ttnn.transformer." + n + ": present")
      print("ttnn.transformer ops:", len([n for n in dir(ttnn.transformer) if not n.startswith("_")]))
      so = open(SP + "/build/lib/_ttnncpp.so", "rb").read()
      for s in (b"QWEN36_GDN_FUSED_UPMATH engaged (prep3", b"QWEN36_AGMM_GBS engaged (mode=", b"QWEN36_AGMM_FWO engaged (mode="):
          print("STRING_OK" if s in so else "STRING_MISSING", s.decode())
          assert s in so
      PY
      ldd $SP/_ttnn.cpython-310-x86_64-linux-gnu.so | grep -E 'ttnncpp|not found' || true
      } 2>&1 | grep -v -e "DEBUG" -e "^Config{" | tee /out/import.log
      test "''${PIPESTATUS[0]}" = 0
    '';
  };
in
{
  inherit
    patchedTree
    wheel
    overlay
    manifest
    withOverlay
    gate-import
    ;
  # nm / readelf / c++filt for gates/gate-2b-b.sh (`nix build -f nix/image/overlay.nix binutils`)
  inherit (pkgs) binutils;
}
