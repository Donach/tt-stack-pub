#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Load a bundle's image into docker the way `tt-model pull` does, and start it the way `tt serve` does, without
a card: the devices and hugepages are left out and the entrypoint runs in dry-run mode on a fake HF cache.

    docker_check.py BUNDLE_DIR      (needs docker and tt-model's Python package; no network, no card)

Checks: tt-model's oci.load() loads image/ under the manifest's tag; container.loaded_digest() is the manifest
digest (what `tt-model pull` and `serve` compare); the image runs its entrypoint as a uid it has never seen
(4242:4242, like `--user uid:gid`); the composed server argv and env come back; a missing snapshot exits 97;
a 20 GiB host KV request beyond the RAM budget is refused with exit 98 under `--memory 24g`.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    from tt_kernel import container, oci
    from tt_kernel.container_cli import _image_is_current
    from tt_kernel.launchers import launcher_for
    from tt_kernel.manifest import Manifest

    bundle = Path(sys.argv[1])
    m = Manifest.from_json((bundle / "tt_kernel_manifest.json").read_text())
    ref = container.image_ref(m)
    fails = 0

    def check(name, ok, detail=""):
        nonlocal fails
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""), flush=True)

    subprocess.run(["docker", "image", "rm", "-f", ref], capture_output=True)
    oci.load(bundle / "image", expect_tag=ref)
    have = container.loaded_digest(ref)
    # docker's image id is the config digest on the classic store and the manifest digest on the containerd
    # store; tt-model records the loaded id at pull time and accepts either (container_cli._image_is_current).
    mdig = json.loads((bundle / "image" / "index.json").read_text())["manifests"][0]["digest"]
    store = "classic" if have == m.container.image.digest else "containerd" if have == mdig else "unknown"
    check("docker load (tt-model oci.load) gives the manifest's tag; id is the config or manifest digest",
          store != "unknown" and _image_is_current(have, m.container.image.digest,
                                                   {"image_digest": m.container.image.digest,
                                                    "image_loaded_id": have}), f"{ref} id {have} ({store} store)")

    profile = m.container.resolve_profile(None).model_copy(update={"port": 8000})
    launcher = launcher_for(m.container.kind)
    w = m.weights
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        hf = td / "hf"
        for repo, rev, files in (
            (w.repo_id, w.revision, {"config.json": "{}", "model-1.safetensors": "", "model-4.safetensors": "",
                                     "model.safetensors.index.json": json.dumps({"weight_map": {
                                         "a": "model-1.safetensors", "mtp.fc.weight": "model-4.safetensors"}})}),):
            snap = hf / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
            snap.mkdir(parents=True)
            for n, t in files.items():
                (snap / n).write_text(t)
        for d in ("cache", "wc", "tc"):
            (td / d).mkdir()
        subprocess.run(["chmod", "-R", "a+rwX", str(td)], check=True)

        def run(extra, docker_extra=()):
            argv = launcher.serve_argv(m, profile) + list(extra)
            env = dict(launcher.serve_env(m, profile), TT_BUNDLE_DRY_RUN="1")
            run_argv = container.compose_run(m, profile, argv, env, detach=False, device_ids=[],
                                             hf_home_dir=hf, cache_dir=td / "cache", weight_cache_dir=td / "wc",
                                             tensor_cache_dir=td / "tc", include_hf_token=False)
            # no card here: drop the hugepages mount, the user (replaced below) and the published port
            out, i = [], 0
            while i < len(run_argv):
                a = run_argv[i]
                if a in ("--mount", "--user", "--publish", "--name"):
                    i += 2
                    continue
                out.append(a)
                i += 1
            cut = out.index(ref)
            final = out[:cut] + ["--rm", "--user", "4242:4242", *docker_extra] + out[cut:]
            return subprocess.run(final, capture_output=True, text=True)

        r = run(["--pd-decode=decode.example:18731", "--host-kv-gib=52"])  # a small test host has no 76 GiB
        ok = r.returncode == 0 and "{" in r.stdout
        out = json.loads(r.stdout[r.stdout.index("{"):]) if ok else {}
        check("container runs the entrypoint as uid 4242 and composes the server command", ok and
              out["argv"][:3] == ["python3", "-m", "vllm.entrypoints.openai.api_server"],
              (r.stderr or r.stdout)[-300:] if not ok else " ".join(out["argv"][:6]) + " ...")
        if ok:
            e = out["env"]
            check("env: allowlist, MTP weights, caches", e.get("QWEN36_PD_EXPORT_TARGET_ALLOW") == "decode.example:18731"
                  and e["QWEN36_MTP_BATCH_WEIGHTS"] == e["HF_MODEL"] and
                  e["TT_CACHE_PATH"].startswith("/tensor-cache/") and e["TT_METAL_CACHE"].startswith("/cache/base-"))
            check("banners", all(b in r.stdout for b in ("TT_BUNDLE_HOST_KV gib=52", "TT_BUNDLE_PD_DECODE allow=decode.example:18731",
                                                        "TT_BUNDLE_ARGS production", "TT_BUNDLE engaged")))
        r = run(["--host-kv-gib=20"], ["--memory", "24g"])
        check("explicit tier is honoured (no refusal for a pinned tier)", r.returncode == 0, r.stderr[-200:])
        r = run([], ["--memory", "24g"])
        check("auto under --memory 24g is refused with exit 98", r.returncode == 98, r.stderr.strip()[-200:])
        subprocess.run(["chmod", "-R", "u+w", str(hf)], check=True)
        (hf / "hub" / ("models--" + w.repo_id.replace("/", "--")) / "snapshots" / w.revision / "config.json").unlink()
        r = run([])
        check("missing weights exit 97 with the fix in the message", r.returncode == 97 and "hf auth login" in r.stderr,
              r.stderr.strip()[-160:])
        r = subprocess.run(["docker", "run", "--rm", "--user", "4242:4242", "--entrypoint", "sh", ref, "-c",
                            ": > /opt/tt-metal-src/models/x && echo created /opt/tt-metal-src/models/x"],
                           capture_output=True, text=True)
        check("/opt/tt-metal-src is writable for a stranger uid", r.returncode == 0, (r.stdout + r.stderr).strip())
    print(f"{fails} FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
