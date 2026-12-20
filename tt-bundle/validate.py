#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check a built bundle directory with tt-model's own code, offline. Exit 0 only when every check passes.

    validate.py BUNDLE_DIR --configs CONFIGS_DIR [--check-hub]

Checks:
  manifest   tt-model reads tt_kernel_manifest.json as a schema 5.1 container package (Manifest.from_json,
             container_cli.is_package_dir: what `tt-model push` and `serve <dir>/tt_kernel_manifest.json` use).
  image      the OCI layout: every blob's sha256 equals its name, layers are uncompressed (digest == diff_id),
             index.json / manifest.json / repositories carry the tag and digest the manifest records, and the
             adapter layer holds exactly code/opt/tt-bundle/*.
  code       code/ hashes to built.code_sha256 (tt-model's own _sha256_tree).
  launch     tt-model's launcher + compose_run build the `docker run` argv that `tt serve --port 8000` runs; its
             container argv goes through entrypoint.translate() on a fake HF cache, and the result must be the
             production command: configs/tt-serving.args.json and configs/tt-serving.env, with only the per-site
             values filled. Run again with --pd-decode and with a small-RAM host.
  scrub      no credential, private address or lab path in the bundle's own text files.
  hub        (--check-hub, needs network and an HF token with access) the pinned weights index exists and names
             the mtp.* tensors (QWEN36_MTP_BATCH_WEIGHTS reads them from the same snapshot).
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import importlib.util
import json
import os
import re
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""), flush=True)
    return bool(ok)


def load_entrypoint(path: Path):
    sys.dont_write_bytecode = True  # never write __pycache__ into the bundle's code/
    spec = importlib.util.spec_from_file_location("tt_bundle_entrypoint", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- image

def check_image(bundle: Path, manifest) -> dict:
    img = bundle / "image"
    blobs = img / "blobs" / "sha256"
    bad = [p.name for p in sorted(blobs.iterdir()) if sha256_file(str(p)) != p.name]
    check("image: every blob's sha256 equals its name", not bad, f"{len(list(blobs.iterdir()))} blobs" +
          (f", bad: {bad[:3]}" if bad else ""))
    check("image: oci-layout", json.loads((img / "oci-layout").read_text()) == {"imageLayoutVersion": "1.0.0"})
    index = json.loads((img / "index.json").read_text())
    desc = index["manifests"]
    check("image: index.json names one image manifest", len(desc) == 1 and desc[0]["mediaType"].endswith(
        "image.manifest.v1+json"))
    man = json.loads((blobs / desc[0]["digest"].split(":")[1]).read_text())
    cfg_d = man["config"]["digest"]
    cfg = json.loads((blobs / cfg_d.split(":")[1]).read_text())
    spec = manifest.container
    tag = spec.image.tag
    repo, t = tag.rsplit(":", 1)
    check("image: config digest == manifest container.image.digest", cfg_d == spec.image.digest, cfg_d)
    check("image: tag is tt-model/<name>:<id12>", tag == f"tt-model/{manifest.name}:{cfg_d[7:19]}", tag)
    ann = desc[0].get("annotations") or {}
    check("image: index annotation names the tag", ann.get("io.containerd.image.name") == f"docker.io/{tag}"
          and ann.get("org.opencontainers.image.ref.name") == t)
    legacy = json.loads((img / "manifest.json").read_text())
    check("image: manifest.json (docker load) names the tag and the layers", legacy[0]["RepoTags"] == [tag]
          and legacy[0]["Config"] == "blobs/sha256/" + cfg_d[7:]
          and [l.split("/")[-1] for l in legacy[0]["Layers"]] == [d[7:] for d in cfg["rootfs"]["diff_ids"]])
    check("image: layers are uncompressed tars (digest == diff_id)",
          [l["digest"] for l in man["layers"]] == cfg["rootfs"]["diff_ids"])
    c = cfg["config"]
    check("image: entrypoint is the adapter", c.get("Entrypoint") == ["/opt/venv/bin/python3",
                                                                      "/opt/tt-bundle/entrypoint.py"])
    last = blobs / man["layers"][-1]["digest"].split(":")[1]
    files, dirs = {}, []
    with tarfile.open(last, "r:") as tf:
        for ti in tf:
            if ti.isfile():
                files[ti.name] = tf.extractfile(ti).read()
            elif ti.isdir():
                dirs.append((ti.name, ti.mode))
    want = {f"opt/tt-bundle/{n}": (bundle / "code/opt/tt-bundle" / n).read_bytes()
            for n in ("entrypoint.py", "serving.json")}
    check("image: adapter layer files == code/opt/tt-bundle/*", files == want, ", ".join(sorted(files)))
    writable = [d for d, m in dirs if d.startswith("opt/tt-metal-src") and m == 0o777]
    check("image: adapter layer makes /opt/tt-metal-src dirs writable", bool(writable), f"{len(writable)} dirs")
    return cfg


# ---------------------------------------------------------------- launch

def read_env_file(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            k, _, v = line.partition("=")
            out[k] = v
    return out


def items(tokens):
    out = []
    for t in tokens:
        if t.startswith("--"):
            k, eq, v = t.partition("=")
            out.append(["--" + k.lstrip("-").replace("_", "-"), [v] if eq else []])
        else:
            out[-1][1].append(t)
    for it in out:
        vals = []
        for v in it[1]:
            try:
                vals.append(json.dumps(json.loads(v), sort_keys=True))
            except ValueError:
                vals.append(v)
        it[1] = vals
    return sorted((k, tuple(v)) for k, v in out)


def fake_hf(root: Path, repo: str, rev: str, files: dict) -> Path:
    snap = root / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
    snap.mkdir(parents=True)
    for n, text in files.items():
        (snap / n).write_text(text)
    return snap


def docker_env(run_argv: list) -> dict:
    env = {}
    for i, a in enumerate(run_argv):
        if a in ("--env", "-e"):
            k, eq, v = run_argv[i + 1].partition("=")
            if eq:
                env[k] = v
    return env


def check_launch(bundle: Path, manifest, configs: Path, ep) -> None:
    from tt_kernel import container
    from tt_kernel.launchers import launcher_for

    spec = manifest.container
    serving = json.loads((bundle / "code/opt/tt-bundle/serving.json").read_text())
    profile = spec.resolve_profile(None).model_copy(update={"port": 8000})
    launcher = launcher_for(spec.kind)
    w = manifest.weights
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        hf = td / "hf"
        idx = json.dumps({"weight_map": {"model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                                         "lm_head.weight": "model-00002-of-00002.safetensors",
                                         "mtp.fc.weight": "model-00002-of-00002.safetensors"}})
        snap = fake_hf(hf, w.repo_id, w.revision, {"config.json": "{}", "model.safetensors.index.json": idx,
                                                     "model-00001-of-00002.safetensors": "",
                                                     "model-00002-of-00002.safetensors": ""})
        proc = td / "proc-root"
        (proc / "proc").mkdir(parents=True)
        (proc / "sys/fs/cgroup").mkdir(parents=True)
        (proc / "sys/fs/cgroup/memory.max").write_text("max")

        def run(extra, avail_gib):
            (proc / "proc/meminfo").write_text(f"MemTotal: 1 kB\nMemAvailable: {avail_gib << 20} kB\n")
            argv = launcher.serve_argv(manifest, profile) + list(extra)
            env = launcher.serve_env(manifest, profile)
            run_argv = container.compose_run(manifest, profile, argv, env, detach=True, device_ids=[0, 1],
                                             hf_home_dir=hf, cache_dir=td / "cache", weight_cache_dir=td / "wc",
                                             tensor_cache_dir=td / "tc",
                                             include_hf_token=False)
            cut = run_argv.index(container.image_ref(manifest))
            cenv = docker_env(run_argv[:cut])
            cenv["HF_HOME"] = str(hf)  # the container's /hf, here the fake cache
            cenv["TT_CACHE_PATH"], cenv["TT_METAL_CACHE"] = "/tensor-cache", "/cache"
            new, out, banners = ep.translate(run_argv[cut + 1:], cenv, serving, str(proc))
            return run_argv, new, out, banners

        run_argv, new, env, banners = run([], 128)
        check("launch: docker run has the devices, hugepages, --ipc host and --publish 8000:8000",
              run_argv.count("--device") == 2 and "--ipc" in run_argv and "8000:8000" in run_argv
              and any("hugepages-1G" in a for a in run_argv), " ".join(run_argv[:6]) + " ...")
        cfg_args = json.loads((configs / "tt-serving.args.json").read_text())
        expect = [a.replace("${MODEL_DIR}", str(snap)).replace("${TT_PORT}", "8000") for a in cfg_args]
        i = expect.index("--served-model-name")
        expect.insert(i + 2, w.repo_id)  # the bundle also serves the weights id, as tt-model's card says
        check("launch: server argv == configs/tt-serving.args.json (+ weights id as a 2nd served name)",
              new[:3] == ep.API_SERVER and items(new[3:]) == items(expect),
              f"{len(new)} tokens")
        check("launch: banner TT_BUNDLE_ARGS production", "TT_BUNDLE_ARGS production" in banners)
        tier = [b for b in banners if b.startswith("TT_BUNDLE_HOST_KV")][0]
        check("launch: 128 GiB host -> production 52 GiB host KV tier", " gib=52 " in tier and "production " in tier,
              tier)
        tensor = f"/tensor-cache/{w.revision[:12]}-p300"
        metal = f"/cache/{serving['metal_cache_key']}"
        subst = {"${MODEL_DIR}": str(snap), "${TT_CACHE_DIR}": tensor, "${TT_METAL_CACHE}": metal,
                 "${MTP_WEIGHTS_DIR}": str(snap), "${PREFIX_MAX_SNAPSHOTS}": "auto"}
        prod = read_env_file(configs / "tt-serving.env")
        diff = []
        for k, v in prod.items():
            for a, b in subst.items():
                v = v.replace(a, b)
            if k == "QWEN36_PD_EXPORT_TARGET_ALLOW":
                if k in env:
                    diff.append(k)
                continue
            if env.get(k) != v:
                diff.append(f"{k}={env.get(k)!r} want {v!r}")
        check("launch: env == configs/tt-serving.env (allowlist unset without --pd-decode)", not diff,
              f"{len(prod)} vars" + (f"; differ: {diff[:4]}" if diff else ""))
        check("launch: no auxiliary weights; QWEN36_MTP_BATCH_WEIGHTS = the weights snapshot",
              not manifest.auxiliary_weights and env.get("QWEN36_MTP_BATCH_WEIGHTS") == str(snap))

        _, new2, env2, b2 = run(["--pd-decode=decode.example:18731"], 128)
        check("launch: --pd-decode sets QWEN36_PD_EXPORT_TARGET_ALLOW and is not passed to vLLM",
              env2.get("QWEN36_PD_EXPORT_TARGET_ALLOW") == "decode.example:18731"
              and not any("pd-decode" in a for a in new2) and items(new2[3:]) == items(expect))
        _, new3, env3, b3 = run([], 60)
        tier3 = [b for b in b3 if b.startswith("TT_BUNDLE_HOST_KV")][0]
        kv = [json.loads(new3[i + 1]) for i, a in enumerate(new3) if a == "--kv-transfer-config"][0]
        check("launch: 60 GiB host -> 36 GiB tier in env and in --kv-transfer-config",
              env3["QWEN36_KV_HOST_TIER_GIB"] == "36" and kv["kv_connector_extra_config"]["host_gib"] == 36
              and "BELOW_PRODUCTION" in tier3, tier3)
        try:
            run([], 20)
            refused = False
        except ep.MemoryRefused:
            refused = True
        check("launch: 20 GiB host is refused (exit 98)", refused)


# ---------------------------------------------------------------- scrub

PATTERNS = {
    "hf token": re.compile(r"hf_[A-Za-z0-9]{30,}"),
    "github token": re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    "private key": re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"),
    "private ipv4": re.compile(r"\b(10\.\d{1,3}|192\.168|172\.(1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"),
    "tailnet ipv4": re.compile(r"\b100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"),
    "host path": re.compile(r"/var/lib/models|/home/[a-z]|/srv/|/nix/store/"),
}


def check_scrub(bundle: Path) -> None:
    hits = []
    paths = [p for p in bundle.iterdir() if p.is_file()] + list((bundle / "provenance").iterdir()) \
        + list((bundle / "code/opt/tt-bundle").iterdir())
    paths = [p for p in paths if p.is_file()]
    for p in paths:
        text = p.read_text(errors="replace")
        for name, rx in PATTERNS.items():
            for m in rx.finditer(text):
                hits.append(f"{p.relative_to(bundle)}: {name}: {m.group(0)[:24]}")
    check("scrub: no credential, private address or lab path in the bundle's own files", not hits,
          f"{len(paths)} files" + (f"; {hits[:5]}" if hits else ""))
    secrets = []
    for p in (bundle / "code").rglob("*"):
        if p.is_file():
            text = p.read_text(errors="replace")
            for name in ("hf token", "github token", "private key", "private ipv4", "tailnet ipv4"):
                if PATTERNS[name].search(text):
                    secrets.append(f"{p.relative_to(bundle)}: {name}")
    check("scrub: no credential or private address in code/", not secrets, "; ".join(secrets[:5]))


# ---------------------------------------------------------------- hub

def check_hub(manifest) -> None:
    from huggingface_hub import hf_hub_download

    ref = manifest.weights
    try:
        p = hf_hub_download(ref.repo_id, "model.safetensors.index.json", revision=ref.revision)
    except Exception as e:  # noqa: BLE001
        check(f"hub: {ref.repo_id}@{ref.revision[:8]} index", False, type(e).__name__)
        return
    wmap = json.load(open(p))["weight_map"]
    mtp = sorted(k for k in wmap if k.startswith("mtp."))
    check(f"hub: {ref.repo_id}@{ref.revision[:8]} index names the MTP head", bool(mtp),
          f"{len(mtp)} mtp.* tensors in {sorted({wmap[k] for k in mtp})}; {len(set(wmap.values()))} shards")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bundle")
    p.add_argument("--configs", required=True)
    p.add_argument("--check-hub", action="store_true")
    a = p.parse_args()
    bundle, configs = Path(a.bundle), Path(a.configs)

    from tt_kernel.build import _sha256_tree
    from tt_kernel.container_cli import is_package_dir
    from tt_kernel.manifest import Manifest

    text = (bundle / "tt_kernel_manifest.json").read_text()
    manifest = Manifest.from_json(text)
    check("manifest: tt-model reads it as schema 5.1 container package",
          manifest.schema_version == "5.1" and manifest.is_container, manifest.name)
    check("manifest: tt-model push accepts the dir (is_package_dir)", is_package_dir(bundle) is not None)
    spec = manifest.container
    check("manifest: one profile, the default", spec.profile_names() == [spec.resolved_default()],
          spec.resolved_default())
    check("manifest: weights pinned by full revision", all(r.revision and len(r.revision) == 40
                                                           for r in manifest.weight_refs))
    check("manifest: README.md and requirements.lock present", (bundle / "README.md").is_file()
          and (bundle / "requirements.lock").is_file())
    check_image(bundle, manifest)
    check("code: code/ digest == built.code_sha256",
          _sha256_tree(bundle / "code") == spec.built.get("code_sha256"))
    ep = load_entrypoint(bundle / "code/opt/tt-bundle/entrypoint.py")
    check_launch(bundle, manifest, configs, ep)
    check_scrub(bundle)
    if a.check_hub:
        check_hub(manifest)
    fails = [n for n, ok, _ in RESULTS if not ok]
    print(f"{len(RESULTS) - len(fails)} PASS, {len(fails)} FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
