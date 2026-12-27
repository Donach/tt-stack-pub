#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the tt-cli bundle (tt-model manifest schema 5.1) of the production TT prefill server.

Run by tt-bundle/default.nix; every input is a Nix store path. Three steps:

  mkbundle.py serving  --release R --env configs/tt-serving.env --args configs/tt-serving.args.json
                       --base BASE_OCI --out serving.json
      The production env and vLLM args, with the per-site values as placeholders the entrypoint fills.
  mkbundle.py image    --base BASE_OCI --release R --serving serving.json --entrypoint entrypoint.py --out IMAGE_OCI
                       [--expect-base-config sha256:...]
      The base image (tt-image `image-serve`) plus one layer: /opt/tt-bundle/{entrypoint.py,serving.json} and
      every directory of /opt/tt-metal-src made writable (tt-model runs the container as the host uid).
      Base blobs are symlinked, not copied. Layers are uncompressed tars, so a blob digest is its diff_id.
  mkbundle.py bundle   --image IMAGE_OCI --release R --serving serving.json ... --out BUNDLE_DIR
      The repo tt-model pushes: tt_kernel_manifest.json and README.md written by tt-model's own code
      (ContainerManifest.to_wire, render_model_card), requirements.lock, LICENSE, NOTICE, code/, provenance/,
      image/ (a symlink to IMAGE_OCI).

Determinism: no wall clock; every time is the base image's `created`; tar entries are sorted, root-owned,
uname/gname empty, GNU format.
"""
from __future__ import annotations

import argparse
import calendar
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
import time

ADAPTER_DIR = "/opt/tt-bundle"
WRITABLE_TREES = ("/opt/tt-metal-src",)
CHUNK = 1 << 20

# configs/tt-serving.env placeholders -> what the entrypoint fills at start (tt-bundle/entrypoint.py).
ENV_PLACEHOLDERS = {
    "HF_MODEL": ("${MODEL_DIR}", "@WEIGHTS_DIR@"),
    "HOME": ("${TT_CACHE_DIR}", "@TENSOR_CACHE@"),
    "TT_CACHE_PATH": ("${TT_CACHE_DIR}", "@TENSOR_CACHE@"),
    "TT_METAL_CACHE": ("${TT_METAL_CACHE}", "@METAL_CACHE@"),
    # The MTP head (15 mtp.* tensors) is in the served checkpoint, byte-identical to the FP8 source checkpoint
    # production read it from; mtp_batch.py reads only the mtp.* keys of the index.
    "QWEN36_MTP_BATCH_WEIGHTS": ("${MTP_WEIGHTS_DIR}", "@WEIGHTS_DIR@"),
    "QWEN36_PD_EXPORT_TARGET_ALLOW": ("${DECODE_HOST}:18731", "@PD_DECODE_ALLOW@"),
    # The SSD snapshot of the host KV tier lives in the writable tensor cache (keyed by the weights revision).
    "QWEN36_KV_HOST_TIER_DISK_DIR": ("${TT_CACHE_DIR}/host-tier", "@TENSOR_CACHE@/host-tier"),
    # The production arm's own value (ttx arm `snapshots = "auto"`): the plugin sizes the snapshot budget.
    "QWEN36_PREFIX_MAX_SNAPSHOTS": ("${PREFIX_MAX_SNAPSHOTS}", "auto"),
}
# vLLM args the bundle sets itself (entrypoint) or that tt-model renders from first-class manifest fields.
ARGS_BY_BUNDLE = ("--model", "--served-model-name", "--host", "--port")
ARGS_FIRST_CLASS = ("--max-num-seqs", "--max-model-len", "--block-size", "--reasoning-parser",
                    "--enable-auto-tool-choice", "--tool-call-parser", "--additional-config")


def die(msg: str) -> None:
    sys.exit("mkbundle.py: " + msg)


def norm(flag: str) -> str:
    return "--" + flag.lstrip("-").replace("_", "-")


def items_of(tokens: list) -> list:
    out = []
    for t in tokens:
        if t.startswith("--"):
            out.append([t, []])
        elif out:
            out[-1][1].append(t)
        else:
            die(f"argument {t!r} has no flag")
    return out


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path: str, obj, *, compact=False) -> bytes:
    data = (json.dumps(obj, separators=(",", ":")) if compact else json.dumps(obj, indent=1, sort_keys=True) + "\n")
    b = data.encode()
    with open(path, "wb") as f:
        f.write(b)
    return b


# ---------------------------------------------------------------- serving.json

def cmd_serving(a) -> None:
    rel = json.load(open(a.release))
    env: dict = {}
    for n, line in enumerate(open(a.env), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        k, sep, v = line.partition("=")
        if not sep:
            die(f"{a.env}:{n}: not KEY=VALUE")
        if k in ENV_PLACEHOLDERS:
            want, new = ENV_PLACEHOLDERS[k]
            if v != want:
                die(f"{a.env}: {k}={v}, expected {want}; update ENV_PLACEHOLDERS with the entrypoint")
            v = new
        elif "${" in v:
            die(f"{a.env}: {k}={v} has a placeholder this bundle does not fill")
        env[k] = v
    mem = rel["memory"]
    if env.get("QWEN36_KV_HOST_TIER_GIB") != str(mem["production_host_kv_gib"]):
        die("QWEN36_KV_HOST_TIER_GIB differs from release.json memory.production_host_kv_gib")
    env["QWEN36_KV_HOST_TIER_GIB"] = "@HOST_KV_GIB@"
    if env.get("MESH_DEVICE") != rel["serve"]["mesh_device"]:
        die("MESH_DEVICE differs from release.json serve.mesh_device")

    raw = json.load(open(a.args))
    args = []
    for k, v in items_of(raw):
        n = norm(k)
        if n in ARGS_BY_BUNDLE:
            if n == "--served-model-name" and v != [rel["served_model_name"]]:
                die("--served-model-name differs from release.json served_model_name")
            continue
        if any("${" in x for x in v):
            die(f"{a.args}: {k} {v} has a placeholder this bundle does not fill")
        if n == "--kv-transfer-config":
            kv = json.loads(v[0])
            if kv["kv_connector_extra_config"].get("host_gib") != mem["production_host_kv_gib"]:
                die("kv-transfer-config host_gib differs from release.json memory.production_host_kv_gib")
        args += [k] + v
    serving = {
        "schema": 1,
        "name": rel["name"],
        "arm": rel["arm"],
        "served_model_name": rel["served_model_name"],
        "weights": rel["weights"],
        "memory": {k: v for k, v in mem.items() if not k.startswith("_")},
        "pd": rel["pd"],
        "mesh_key": rel["serve"]["mesh_device"].lower(),
        # JIT kernels depend on the code in the base image: key the kernel cache on it.
        "metal_cache_key": "base-" + read_layout(a.base)[2].split(":", 1)[1][:12],
        "env": env,
        "args": args,
    }
    write_json(a.out, serving)


# ---------------------------------------------------------------- OCI

def read_layout(path: str) -> tuple[dict, dict, str]:
    """(image manifest, config, config digest) of the single image in an OCI layout (nested indexes allowed)."""
    def blob(d):
        return os.path.join(path, "blobs", "sha256", d.split(":", 1)[1])
    desc = json.load(open(os.path.join(path, "index.json")))["manifests"]
    if len(desc) != 1:
        die(f"{path}: expected one image in index.json, found {len(desc)}")
    d = desc[0]
    while d["mediaType"].endswith("image.index.v1+json") or d["mediaType"].endswith("manifest.list.v2+json"):
        inner = json.load(open(blob(d["digest"])))["manifests"]
        inner = [m for m in inner if m.get("platform", {}).get("architecture", "amd64") == "amd64"]
        if len(inner) != 1:
            die(f"{path}: expected one amd64 manifest")
        d = inner[0]
    man = json.load(open(blob(d["digest"])))
    cfg_d = man["config"]["digest"]
    cfg = json.load(open(blob(cfg_d)))
    if len(man["layers"]) != len(cfg["rootfs"]["diff_ids"]):
        die(f"{path}: layer count differs from diff_ids")
    for l, diff in zip(man["layers"], cfg["rootfs"]["diff_ids"]):
        if l["mediaType"] not in ("application/vnd.oci.image.layer.v1.tar",
                                  "application/vnd.docker.image.rootfs.diff.tar") or l["digest"] != diff:
            die(f"{path}: layer {l['digest']} is not an uncompressed tar equal to its diff_id")
    return man, cfg, cfg_d


def writable_dirs(base: str, man: dict, roots=WRITABLE_TREES) -> list[str]:
    """Every directory under `roots` in the base image, applying whiteouts layer by layer."""
    dirs: set = set()
    for l in man["layers"]:
        with tarfile.open(os.path.join(base, "blobs", "sha256", l["digest"].split(":", 1)[1]), "r:") as tf:
            for ti in tf:
                name = ti.name[2:] if ti.name.startswith("./") else ti.name
                p = "/" + name.strip("/")
                if not any(p == r or p.startswith(r + "/") for r in roots + tuple(os.path.dirname(r) for r in roots)):
                    continue
                parent, b = os.path.split(p)
                if b == ".wh..wh..opq":
                    dirs = {d for d in dirs if not d.startswith(parent + "/")}
                elif b.startswith(".wh."):
                    gone = parent + "/" + b[4:]
                    dirs = {d for d in dirs if d != gone and not d.startswith(gone + "/")}
                elif ti.isdir() and any(p == r or p.startswith(r + "/") for r in roots):
                    dirs.add(p)
                elif not ti.isdir():
                    dirs.discard(p)
    return sorted(dirs)


def tar_layer(out_dir: str, files: dict, dirs: dict, epoch: int) -> tuple[str, int]:
    """files: image path -> bytes; dirs: image path -> mode. Returns (sha256 hex, size)."""
    entries = {p: ("d", m) for p, m in dirs.items()}
    entries.update({p: ("f", b) for p, b in files.items()})
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as tf:
        for p in sorted(entries, key=lambda s: s.split("/")):
            kind, val = entries[p]
            ti = tarfile.TarInfo(p.lstrip("/") + ("/" if kind == "d" else ""))
            ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = epoch, 0, 0, "", ""
            if kind == "d":
                ti.type, ti.mode = tarfile.DIRTYPE, val
                tf.addfile(ti)
            else:
                ti.type, ti.mode, ti.size = tarfile.REGTYPE, 0o755 if p.endswith(".py") else 0o644, len(val)
                tf.addfile(ti, io.BytesIO(val))
    data = buf.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    with open(os.path.join(out_dir, digest), "wb") as f:
        f.write(data)
    return digest, len(data)


def cmd_image(a) -> None:
    rel = json.load(open(a.release))
    man, cfg, base_cfg_d = read_layout(a.base)
    if a.expect_base_config and base_cfg_d != a.expect_base_config:
        die(f"base image config is {base_cfg_d}, release.json pins {a.expect_base_config}")
    epoch = calendar.timegm(time.strptime(cfg["created"][:19], "%Y-%m-%dT%H:%M:%S"))
    blobs = os.path.join(a.out, "blobs", "sha256")
    os.makedirs(blobs)
    for l in man["layers"]:
        name = l["digest"].split(":", 1)[1]
        src = os.path.realpath(os.path.join(a.base, "blobs", "sha256", name))
        dst = os.path.join(blobs, name)
        if not os.path.lexists(dst):
            if a.copy:
                shutil.copyfile(src, dst)
            else:
                os.symlink(src, dst)

    files = {
        ADAPTER_DIR + "/entrypoint.py": open(a.entrypoint, "rb").read(),
        ADAPTER_DIR + "/serving.json": open(a.serving, "rb").read(),
    }
    dirs = {ADAPTER_DIR: 0o755}
    wd = writable_dirs(a.base, man)
    dirs.update({d: 0o777 for d in wd})
    digest, size = tar_layer(blobs, files, dirs, epoch)
    print(f"adapter layer {digest[:12]}  {size} bytes  {len(files)} files  {len(wd)} writable dirs", flush=True)

    new = dict(cfg)
    c = dict(cfg.get("config") or {})
    c["Entrypoint"] = ["/opt/venv/bin/python3", ADAPTER_DIR + "/entrypoint.py"]
    c["Cmd"] = ["--help"]
    c["Env"] = list(c.get("Env") or []) + [f"TT_BUNDLE_DIR={ADAPTER_DIR}"]
    labels = dict(c.get("Labels") or {})
    labels.update({
        "org.opencontainers.image.title": rel["name"],
        "org.opencontainers.image.licenses": "Apache-2.0",
        "org.tenstorrent.tt-model.tt-metal": rel["provenance"]["tt_metal"]["sha"],
        "io.tt-stack-pub.base-image": f"{rel['base_image']['tag']}@{base_cfg_d}",
        "io.tt-stack-pub.arm": rel["arm"],
    })
    c["Labels"] = labels
    new["config"] = c
    new["history"] = list(cfg.get("history") or []) + [{
        "created": cfg["created"], "created_by": "nix: tt-bundle adapter (entrypoint, production env, writable dirs)",
        "comment": "tt-bundle/mkbundle.py"}]
    new["rootfs"] = {"type": "layers", "diff_ids": cfg["rootfs"]["diff_ids"] + ["sha256:" + digest]}
    cfg_b = json.dumps(new, separators=(",", ":"), ensure_ascii=False).encode()
    cfg_d = hashlib.sha256(cfg_b).hexdigest()
    open(os.path.join(blobs, cfg_d), "wb").write(cfg_b)
    layers = [{"mediaType": "application/vnd.oci.image.layer.v1.tar", "digest": l["digest"], "size": l["size"]}
              for l in man["layers"]] + [{"mediaType": "application/vnd.oci.image.layer.v1.tar",
                                           "digest": "sha256:" + digest, "size": size}]
    manifest = {"schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
                "config": {"mediaType": "application/vnd.oci.image.config.v1+json",
                           "digest": "sha256:" + cfg_d, "size": len(cfg_b)}, "layers": layers}
    m_b = json.dumps(manifest, separators=(",", ":")).encode()
    m_d = hashlib.sha256(m_b).hexdigest()
    open(os.path.join(blobs, m_d), "wb").write(m_b)
    # tt-model's tag scheme (build.retag_to_digest): tt-model/<name>:<first 12 hex of the image id>.
    repo, tag = f"tt-model/{rel['name']}", cfg_d[:12]
    index = {"schemaVersion": 2, "mediaType": "application/vnd.oci.image.index.v1+json",
             "manifests": [{"mediaType": "application/vnd.oci.image.manifest.v1+json", "digest": "sha256:" + m_d,
                            "size": len(m_b), "annotations": {
                                "io.containerd.image.name": f"docker.io/{repo}:{tag}",
                                "org.opencontainers.image.ref.name": tag}}]}
    write_json(os.path.join(a.out, "index.json"), index, compact=True)
    write_json(os.path.join(a.out, "oci-layout"), {"imageLayoutVersion": "1.0.0"}, compact=True)
    write_json(os.path.join(a.out, "manifest.json"), [{
        "Config": "blobs/sha256/" + cfg_d, "RepoTags": [f"{repo}:{tag}"],
        "Layers": ["blobs/sha256/" + d.split(":", 1)[1] for d in new["rootfs"]["diff_ids"]]}], compact=True)
    write_json(os.path.join(a.out, "repositories"), {repo: {tag: digest}}, compact=True)
    print(f"image tt-model/{rel['name']}:{tag}  config sha256:{cfg_d}  manifest sha256:{m_d}  "
          f"layers {len(layers)}  base {base_cfg_d}")


# ---------------------------------------------------------------- bundle dir

def requirements_lock(venv_lock: str, exclude=("ttnn", "vllm", "vllm-tt-plugin")) -> str:
    d = json.load(open(venv_lock))
    key = lambda n: re.sub(r"[-_.]+", "-", n).lower()  # noqa: E731
    skip = {key(n) for n in exclude}
    rows = {}
    for w in d["wheels"]:
        if key(w["name"]) in skip:
            continue
        rows[key(w["name"])] = f"{w['name']}=={w['version']} --hash=sha256:{w['sha256']}"
    return "".join(rows[k] + "\n" for k in sorted(rows))


def authored_manifest(rel: dict, serving: dict, plugin: dict) -> dict:
    """The tt-model.yaml an author would write, as a dict (tt_kernel.container_manifest.ContainerManifest)."""
    first: dict = {}
    rest: list = []
    for k, v in items_of(serving["args"]):
        n = norm(k)
        if n in ARGS_FIRST_CLASS:
            first[n] = v
        else:
            rest.append(k if not v else [k] + v)
    s = rel["serve"]
    return {
        "schema": "5.1",
        "repo": rel["bundle_repo"],
        "name": rel["name"],
        "weights": dict(rel["weights"]),
        "kind": "vllm-plugin",
        "arch": "blackhole",
        "source": {"tt_metal": {"repo": rel["provenance"]["tt_metal"]["repo"],
                                "ref": rel["provenance"]["tt_metal"]["sha"],
                                "sha": rel["provenance"]["tt_metal"]["sha"]},
                   "code": ["models/demos/blackhole/qwen36"], "ubuntu": "22.04", "python": "3.10"},
        "image": {"registry": "hf"},
        "runtime": {"vllm": {"version": rel["provenance"]["vllm_version"]},
                    "plugin": {"repo": plugin["repo"], "ref": plugin["commit"], "sha": plugin["commit"]},
                    "lock": "requirements.lock"},
        "serve": {
            "hardware": s["hardware"], "mesh_device": s["mesh_device"], "port": s["port"],
            "max_model_len": int(first["--max-model-len"][0]),
            "max_num_seqs": int(first["--max-num-seqs"][0]),
            "block_size": int(first["--block-size"][0]),
            "capabilities": {"tool_parser": first["--tool-call-parser"][0],
                             "reasoning_parser": first["--reasoning-parser"][0]},
            "additional_config": json.loads(first["--additional-config"][0]),
            "args": rest,
            "env": {},
        },
        "serve_profiles": [{"name": s["profile"], "description": s["profile_description"]}],
        "default_profile": s["profile"],
        "card": {k: v for k, v in rel["card"].items() if not k.startswith("_")},
    }


def cmd_bundle(a) -> None:
    from tt_kernel import __version__ as tt_model_version
    from tt_kernel.build import _sha256_tree, render_model_card
    from tt_kernel.container_manifest import ContainerManifest
    from pathlib import Path

    rel = json.load(open(a.release))
    serving = json.load(open(a.serving))
    _, cfg, cfg_d = read_layout(a.image)
    out = a.out
    os.makedirs(os.path.join(out, "code"))
    os.makedirs(os.path.join(out, "provenance"))

    # code/: the files the image adds over the tt-metal / plugin release trees, at their image paths.
    for f in json.load(open(a.serve_files)):
        dst = os.path.join(out, "code", f["dst"].lstrip("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(a.tt_image, f["src"]), dst)
    for name, src in (("entrypoint.py", a.entrypoint), ("serving.json", a.serving)):
        dst = os.path.join(out, "code", ADAPTER_DIR.lstrip("/"), name)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)

    created = cfg["created"]
    tag = f"tt-model/{rel['name']}:{cfg_d.split(':', 1)[1][:12]}"
    built = {
        "image": tag,
        "image_digest": cfg_d,
        "repo": rel["bundle_repo"],
        "tt_model_version": tt_model_version,
        "created_at": created,
        "tt_metal": {"sha": rel["provenance"]["tt_metal"]["sha"], "remote": rel["provenance"]["tt_metal"]["repo"],
                     "pushed": True, "dirty": False, "mode": "prebuilt",
                     "describe": rel["provenance"]["tt_metal"]["describe"]},
        "base_image": {"ref": rel["base_image"]["tag"],
                       "id": cfg["config"]["Labels"]["io.tt-stack-pub.base-image"].rsplit("@", 1)[1]},
        "code_sha256": _sha256_tree(Path(out) / "code"),
        "arm": rel["arm"],
        "builder": "tt-stack-pub tt-bundle/mkbundle.py (Nix); image = tt-image image-serve + adapter layer",
    }
    plugin = json.load(open(a.sources_lock))["plugin"]
    built["plugin"] = {"sha": plugin["commit"], "repo": plugin["repo"]}
    m = ContainerManifest.model_validate(authored_manifest(rel, serving, plugin))
    m.validate_semantics()
    open(os.path.join(out, "README.md"), "w").write(render_model_card(m, built))
    wire = m.to_wire(image_tag=tag, digest=cfg_d, tt_metal_version=rel["provenance"]["tt_metal"]["describe"],
                     tt_kernel_version=tt_model_version, built=built, code_dir="code",
                     hostname="tt-stack-pub-nix", created_at=created)
    open(os.path.join(out, "tt_kernel_manifest.json"), "w").write(wire.to_json())
    open(os.path.join(out, "requirements.lock"), "w").write(requirements_lock(a.venv_lock))
    shutil.copyfile(a.license, os.path.join(out, "LICENSE"))
    shutil.copyfile(a.notice, os.path.join(out, "NOTICE"))
    for name, src in (("tt-image-pins.json", a.pins), ("tt-image-sources.lock.json", a.sources_lock),
                      ("tt-image-venv-lock.json", a.venv_lock), ("release.json", a.release),
                      ("serving.json", a.serving)):
        shutil.copyfile(src, os.path.join(out, "provenance", name))
    os.symlink(os.path.realpath(a.image), os.path.join(out, "image"))
    print(f"bundle {rel['bundle_repo']}  image {tag}  code {built['code_sha256'][:16]}")


# ---------------------------------------------------------------- stub base (tests)

def cmd_stub(a) -> None:
    """A small stand-in for the tt-image base, in mkimage.py's layout shape (index -> index -> manifest):
    layer 1 = the tree at --root (files, links, dirs), layer 2 = a whiteout of --whiteout. For offline tests of
    `image` and `bundle`; it does not run vLLM."""
    epoch = 1790667871
    blobs = os.path.join(a.out, "blobs", "sha256")
    os.makedirs(blobs)
    layers = []
    for n, spec in enumerate(("tree", "whiteout")):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as tf:
            if spec == "tree":
                for dp, dn, fn in os.walk(a.root):
                    links = [d for d in dn if os.path.islink(os.path.join(dp, d))]
                    dn[:] = sorted(d for d in dn if d not in links)
                    for x in [dp] + [os.path.join(dp, f) for f in sorted(fn + links)]:
                        rel = os.path.relpath(x, a.root)
                        if rel == ".":
                            continue
                        ti = tf.gettarinfo(x, rel)
                        ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = epoch, 0, 0, "", ""
                        ti.mode = 0o755 if (ti.isdir() or ti.mode & 0o111) else 0o644
                        if ti.isreg():
                            with open(x, "rb") as f:
                                tf.addfile(ti, f)
                        else:
                            tf.addfile(ti)
            else:
                parent, b = os.path.split(a.whiteout.strip("/"))
                ti = tarfile.TarInfo(parent + "/.wh." + b)
                ti.mtime = epoch
                tf.addfile(ti)
        data = buf.getvalue()
        d = hashlib.sha256(data).hexdigest()
        open(os.path.join(blobs, d), "wb").write(data)
        layers.append((d, len(data)))
    history = ["tree", "whiteout"]
    if a.repeat_last_layer:
        layers.append(layers[-1])
        history.append("whiteout")
    cfg = {"architecture": "amd64", "os": "linux", "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch)),
           "config": {"Env": ["PATH=/opt/venv/bin:/usr/bin:/bin", "TT_METAL_HOME=/opt/tt-metal-src"],
                      "Cmd": ["/bin/bash"], "WorkingDir": "/opt/tt-metal-src"},
           "history": [{"created_by": "stub " + s} for s in history],
           "rootfs": {"type": "layers", "diff_ids": ["sha256:" + d for d, _ in layers]}}
    cb = json.dumps(cfg, separators=(",", ":")).encode()
    cd = hashlib.sha256(cb).hexdigest()
    open(os.path.join(blobs, cd), "wb").write(cb)
    man = {"schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
           "config": {"mediaType": "application/vnd.oci.image.config.v1+json", "digest": "sha256:" + cd,
                      "size": len(cb)},
           "layers": [{"mediaType": "application/vnd.oci.image.layer.v1.tar", "digest": "sha256:" + d, "size": n}
                      for d, n in layers]}
    mb = json.dumps(man, separators=(",", ":")).encode()
    md = hashlib.sha256(mb).hexdigest()
    open(os.path.join(blobs, md), "wb").write(mb)
    inner = {"schemaVersion": 2, "mediaType": "application/vnd.oci.image.index.v1+json",
             "manifests": [{"mediaType": "application/vnd.oci.image.manifest.v1+json", "digest": "sha256:" + md,
                            "size": len(mb), "platform": {"architecture": "amd64", "os": "linux"}}]}
    ib = json.dumps(inner, separators=(",", ":")).encode()
    idg = hashlib.sha256(ib).hexdigest()
    open(os.path.join(blobs, idg), "wb").write(ib)
    write_json(os.path.join(a.out, "index.json"), {"schemaVersion": 2, "manifests": [{
        "mediaType": "application/vnd.oci.image.index.v1+json", "digest": "sha256:" + idg, "size": len(ib)}]},
        compact=True)
    write_json(os.path.join(a.out, "oci-layout"), {"imageLayoutVersion": "1.0.0"}, compact=True)
    print("sha256:" + cd)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serving")
    for k in ("release", "env", "args", "base", "out"):
        s.add_argument("--" + k, required=True)
    s = sub.add_parser("image")
    for k in ("base", "release", "serving", "entrypoint", "out"):
        s.add_argument("--" + k, required=True)
    s.add_argument("--expect-base-config")
    s.add_argument("--copy", action="store_true", help="copy base blobs instead of symlinking them")
    s = sub.add_parser("bundle")
    for k in ("image", "release", "serving", "entrypoint", "serve-files", "tt-image", "venv-lock", "pins",
              "sources-lock", "license", "notice", "out"):
        s.add_argument("--" + k, required=True)
    s = sub.add_parser("stub-base")
    s.add_argument("--repeat-last-layer", action="store_true")
    for k in ("root", "whiteout", "out"):
        s.add_argument("--" + k, required=True)
    a = p.parse_args()
    {"serving": cmd_serving, "image": cmd_image, "bundle": cmd_bundle, "stub-base": cmd_stub}[a.cmd](a)


if __name__ == "__main__":
    main()
