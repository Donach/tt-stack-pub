#!/usr/bin/env python3
"""Build, check and publish the serving images and `tt serve` bundles listed in publish/targets.json.

  python3 -I publish/publish.py list
  python3 -I publish/publish.py check [--target NAME]...      # build + verify, no credentials
  python3 -I publish/publish.py push --target NAME [--what image,bundle] [--dry-run]

Every build is a Nix build of a flake attribute. The CI runner substitutes from the cluster Attic
cache, and its post-build hook uploads what it builds, so an image that production or an earlier
run already built is downloaded, not rebuilt.

`push` runs `check` first and stops on any failure. Then:
  image   skopeo copies the OCI layout to <repo>:<tag> and <repo>:<tag>-<commit12>. The registry
          already has the unchanged layers, so only new layers are uploaded. The pushed config
          digest must equal the pins.
  bundle  the bundle is copied out of the Nix store and uploaded with `tt-model push`. If the
          target has "catalog": true, `tt-model publish` keeps the community-catalog listing.

Credentials come only from the environment: GHCR_TOKEN (and optional GHCR_USER) for images,
HF_TOKEN for bundles. They are never printed.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGETS = os.path.join(ROOT, "publish", "targets.json")


def log(msg):
    print(f"[publish] {msg}", flush=True)


def run(cmd, **kw):
    log("$ " + " ".join(cmd))
    return subprocess.run(cmd, cwd=ROOT, check=True, **kw)


def nix_build(attr):
    out = subprocess.run(
        ["nix", "build", f".#{attr}", "--no-link", "--print-out-paths", "-L"],
        cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True,
    ).stdout.split()
    if len(out) != 1:
        sys.exit(f"nix build .#{attr}: expected one output, got {out}")
    log(f"{attr} -> {out[0]}")
    return out[0]


def tool(pkg, *args):
    # Tools come from the flake's own nixpkgs pin, so they are cached like the rest.
    return ["nix", "run", "--inputs-from", ".", f"nixpkgs#{pkg}", "--", *args]


def load_targets():
    with open(TARGETS) as f:
        return json.load(f)


def check_target(name, t, what):
    result = {}
    if "image" in what and "image" in t:
        im = t["image"]
        out = nix_build(im["attr"])
        run([sys.executable, "-I", os.path.join(ROOT, im["verify"]), out, os.path.join(ROOT, im["pins"])])
        result["image"] = out
    if "bundle" in what and "bundle" in t:
        b = t["bundle"]
        result["bundle"] = nix_build(b["attr"])
        if b.get("check"):
            nix_build(b["check"])
    return result


def commit12():
    return subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT, check=True,
                          stdout=subprocess.PIPE, text=True).stdout.strip()


def push_image(t, out, dry_run):
    im = t["image"]
    token = os.environ.get("GHCR_TOKEN")
    if not token and not dry_run:
        sys.exit("GHCR_TOKEN is not set")
    repo, tag = im["repo"], im["tag"]
    user = os.environ.get("GHCR_USER") or repo.split("/")[1]
    tags = [tag, f"{tag}-{commit12()}"]
    if dry_run:
        log(f"dry run: would push {out} to " + ", ".join(f"{repo}:{x}" for x in tags))
        return
    with tempfile.TemporaryDirectory(prefix="publish-auth-") as d:
        auth = os.path.join(d, "auth.json")
        env = dict(os.environ, XDG_RUNTIME_DIR=d)
        subprocess.run(tool("skopeo", "login", "--authfile", auth, "-u", user, "--password-stdin",
                            repo.split("/")[0]), cwd=ROOT, check=True, input=token, text=True, env=env)
        for x in tags:
            run(tool("skopeo", "--insecure-policy", "copy", "--dest-authfile", auth,
                     "--dest-compress-format", "gzip", f"oci:{out}:{tag}", f"docker://{repo}:{x}"), env=env)
        raw = subprocess.run(tool("skopeo", "inspect", "--authfile", auth, "--raw", f"docker://{repo}:{tag}"),
                             cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True, env=env).stdout
    manifest = json.loads(raw)
    pins = json.load(open(os.path.join(ROOT, im["pins"])))
    got = manifest.get("config", {}).get("digest")
    if got != pins["config"]:
        sys.exit(f"pushed config {got} != pinned {pins['config']}")
    log(f"PASS: {repo}:{tag} config {got} equals the pins ({len(manifest.get('layers', []))} layers)")


def push_bundle(t, out, dry_run):
    b = t["bundle"]
    if not os.environ.get("HF_TOKEN") and not dry_run:
        sys.exit("HF_TOKEN is not set")
    if dry_run:
        log(f"dry run: would push {out} to hf:{b['hf_repo']}" + (" and keep the catalog listing" if b.get("catalog") else ""))
        return
    # tt-model push writes into the directory, so copy the bundle out of the store first.
    with tempfile.TemporaryDirectory(prefix="publish-bundle-", dir=os.environ.get("RUNNER_TEMP")) as d:
        stage = os.path.join(d, "stage")
        shutil.copytree(out, stage, symlinks=False)
        for dirpath, dirnames, filenames in os.walk(stage):
            for n in dirnames + filenames:
                p = os.path.join(dirpath, n)
                os.chmod(p, os.stat(p).st_mode | 0o200)
        # Visibility flags are left out on purpose: an existing repo keeps its visibility.
        run(["nix", "run", ".#tt-model", "--", "push", stage, "--repo", b["hf_repo"]])
    if b.get("catalog"):
        run(["nix", "run", ".#tt-model", "--", "publish", b["hf_repo"]])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    c = sub.add_parser("check")
    c.add_argument("--target", action="append")
    c.add_argument("--what", default="image,bundle")
    p = sub.add_parser("push")
    p.add_argument("--target", required=True)
    p.add_argument("--what", default="image,bundle")
    p.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    targets = load_targets()
    if a.cmd == "list":
        for name, t in targets.items():
            print(name, "-", t.get("description", ""))
        return
    names = [a.target] if a.cmd == "push" else (a.target or list(targets))
    what = {w.strip() for w in a.what.split(",") if w.strip()}
    if not what <= {"image", "bundle"}:
        sys.exit(f"--what: unknown {sorted(what - {'image', 'bundle'})}")
    for name in names:
        if name not in targets:
            sys.exit(f"unknown target {name!r}; known: {', '.join(targets)}")
    for name in names:
        log(f"== {name}")
        outs = check_target(name, targets[name], what)
        if a.cmd == "push":
            if "image" in outs:
                push_image(targets[name], outs["image"], a.dry_run)
            if "bundle" in outs:
                push_bundle(targets[name], outs["bundle"], a.dry_run)
    log("done")


if __name__ == "__main__":
    main()
