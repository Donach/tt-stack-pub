#!/usr/bin/env python3
"""Stage 1 of nixifying vllm-tt:k2-mr-pk3r: rebuild the image's source trees from pinned inputs.

    stage-tree.py --work /path/to/work [--lock images/pk3r-b0332226/sources.lock.json]

Produces, under the work dir:
    metal/    what the image holds at /opt/tt-metal-src
    plugin/   what the image holds at /opt/vllm-tt-plugin (a checkout without .git)
    builder/  scratch only: the build container's /tt-metal source tree, from which the image's
              per-stage kernel .cpp copies were taken (docker/build-k2-mr-pk*.sh `docker cp`).
              It is NOT an image tree and is not compared.

Every input comes from sources.lock.json: git commits (fork, plugin, the Thatch-cloud wire-k2
script) or files pinned by sha256 (patches, scripts, the K-op trees). Nothing is read from the
image archive. Any mismatch is a refusal (exit 2), never a fallback. Compiled outputs
(.so, .pyc, egg-info, build dirs) are not produced; compare-tree.py classifies them.

The script is idempotent: a work dir whose STAGED.json matches the lock and whose trees still hash
to the recorded values is left alone; anything else is rebuilt from the cached fetches.
Network: GitHub over anonymous HTTPS (fork, plugin) and raw.githubusercontent.com (one file).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_LOCK = REPO / "images/pk3r-b0332226/sources.lock.json"


class Refused(RuntimeError):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd, cwd=None, env=None, stdin=None, capture=True, check=True):
    e = dict(os.environ)
    e.update({"LC_ALL": "C", "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null",
              "GIT_TERMINAL_PROMPT": "0"})
    if env:
        e.update(env)
    r = subprocess.run(cmd, cwd=cwd, env=e, input=stdin, capture_output=capture, check=False)
    if check and r.returncode:
        raise Refused(f"command failed ({r.returncode}): {' '.join(map(str, cmd))}\n"
                      f"{(r.stderr or b'').decode(errors='replace')[-2000:]}")
    return r


def git(repo: Path, *args, **kw) -> str:
    return run(["git", "-C", str(repo), *args], **kw).stdout.decode().strip()


def pinned_local(entry: dict) -> Path:
    """A repo file pinned by sha256: {"path": ..., "sha256": ...}."""
    p = REPO / entry["path"]
    if not p.is_file():
        raise Refused(f"pinned input missing: {entry['path']}")
    got = sha256_file(p)
    if got != entry["sha256"]:
        raise Refused(f"sha256 mismatch for {entry['path']}: lock {entry['sha256']}, file {got}")
    return p


# ---------------------------------------------------------------------------------------------
# tree hash (same definition as compare-tree.py)
# ---------------------------------------------------------------------------------------------
def scan_tree(root: Path) -> dict:
    rows = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for name in sorted(dirnames + filenames):
            full = os.path.join(dirpath, name)
            st = os.lstat(full)
            rel = os.path.relpath(full, root)
            if stat.S_ISLNK(st.st_mode):
                rows[rel] = ("l", "0777", os.readlink(full))
            elif stat.S_ISREG(st.st_mode):
                rows[rel] = ("f", format(stat.S_IMODE(st.st_mode), "04o"), sha256_file(Path(full)))
    return rows


def tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    rows = scan_tree(root)
    for rel in sorted(rows):
        t, mode, digest = rows[rel]
        h.update(f"{rel}\0{t}\0{mode}\0{digest}\n".encode())
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------
# git fetches
# ---------------------------------------------------------------------------------------------
def fetch_commit(cache: Path, name: str, url: str, commit: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise Refused(f"{name}: commit must be a full 40-hex id")
    repo = cache / f"{name}.git"
    if not repo.exists():
        run(["git", "init", "-q", "--bare", str(repo)])
    have = run(["git", "-C", str(repo), "cat-file", "-e", commit + "^{commit}"], check=False)
    if have.returncode:
        run(["git", "-C", str(repo), "-c", "http.version=HTTP/1.1", "fetch", "-q", "--depth", "1", url, commit])
    if git(repo, "rev-parse", commit + "^{commit}") != commit:
        raise Refused(f"{name}: fetched object is not {commit}")
    return repo


def extract_archive(repo: Path, rev: str, dest: Path, abbrev: int | None = None) -> None:
    dest.mkdir(parents=True)
    cmd = ["git", "-C", str(repo)]
    if abbrev:
        cmd += ["-c", f"core.abbrev={abbrev}"]
    cmd += ["archive", "--format=tar", rev]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                         env={**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"})
    t = subprocess.run(["tar", "-x", "--no-same-owner", "--no-same-permissions", "-C", str(dest)],
                       stdin=p.stdout, capture_output=True)
    p.stdout.close()
    if p.wait() or t.returncode:
        raise Refused("git archive | tar failed: " + t.stderr.decode(errors="replace"))


# ---------------------------------------------------------------------------------------------
# metal
# ---------------------------------------------------------------------------------------------
def make_graft_commit(cache: Path, lock: dict) -> tuple[Path, str]:
    """Rebuild the commit Dockerfile.vllm-tt-src made with `git add -A && git commit`.

    Its hash is baked into cmake/version.cmake by `git archive` (export-subst), so the commit has
    to be reproduced exactly: fork tree + .fork-commit + the A-op diff, one fixed timestamp.
    """
    fork, g = lock["fork"], lock["graft"]
    repo = fetch_commit(cache, "fork", fork["repo"], fork["commit"])
    if git(repo, "rev-parse", fork["commit"] + "^{tree}") != fork["tree"]:
        raise Refused("fork commit's tree does not match the lock")
    gitlinks = sorted(
        f"{m.split()[2]}\t{n}" for m, n in
        (line.split("\t", 1) for line in git(repo, "ls-tree", "-r", fork["commit"]).splitlines())
        if m.startswith("160000"))
    want = sorted(f"{s['commit']}\t{s['path']}" for s in fork["submodules"])
    if gitlinks != want:
        raise Refused(f"fork submodule gitlinks differ from the lock:\n{gitlinks}\n{want}")
    diff = pinned_local(g["diff"])
    idx = cache / "graft.index"
    idx.unlink(missing_ok=True)
    env = {"GIT_INDEX_FILE": str(idx), "GIT_DIR": str(repo)}
    run(["git", "read-tree", fork["commit"]], env=env)
    blob = run(["git", "hash-object", "-w", "--stdin"], env=env, stdin=(fork["commit"] + "\n").encode()).stdout.decode().strip()
    run(["git", "update-index", "--add", "--cacheinfo", f"100644,{blob},.fork-commit"], env=env)
    run(["git", "apply", "--cached", "--whitespace=nowarn", str(diff)], env=env)
    tree = run(["git", "write-tree"], env=env).stdout.decode().strip()
    if tree != g["expected_tree"]:
        raise Refused(f"graft tree {tree} != lock {g['expected_tree']}")
    stamp = f"{g['timestamp']} {g['tz']}"
    cenv = {**env, "GIT_AUTHOR_NAME": g["name"], "GIT_AUTHOR_EMAIL": g["email"], "GIT_AUTHOR_DATE": stamp,
            "GIT_COMMITTER_NAME": g["name"], "GIT_COMMITTER_EMAIL": g["email"], "GIT_COMMITTER_DATE": stamp}
    commit = run(["git", "commit-tree", tree, "-p", fork["commit"]], env=cenv,
                 stdin=(g["message"] + "\n").encode()).stdout.decode().strip()
    if commit != g["expected_commit"]:
        raise Refused(f"graft commit {commit} != lock {g['expected_commit']}")
    run(["git", "update-ref", "refs/stage/graft", commit], env={"GIT_DIR": str(repo)})
    return repo, commit


def apply_git_patch(tree: Path, patch: Path) -> None:
    env = {"GIT_CEILING_DIRECTORIES": str(tree.parent)}
    run(["git", "apply", "--check", str(patch)], cwd=tree, env=env)
    run(["git", "apply", str(patch)], cwd=tree, env=env)


def apply_gnu_patch(tree: Path, patch: Path) -> None:
    run(["patch", "-p1", "--fuzz=0", "--forward", "-s", "-i", str(patch)], cwd=tree)


def apply_patch(tree: Path, step: dict) -> None:
    p = pinned_local(step)
    (apply_git_patch if step["tool"] == "git-apply" else apply_gnu_patch)(tree, p)


def exec_script(path: Path, source: str, replacements: list[tuple[str, str]], env: dict, tag: str) -> None:
    """Run a pinned helper script with exact-count text substitutions, in a clean interpreter."""
    for old, new in replacements:
        if source.count(old) != 1:
            raise Refused(f"{tag}: anchor not found exactly once: {old[:60]!r}")
        source = source.replace(old, new)
    tmp = path.parent / (tag + ".py")
    tmp.write_text(source)
    run([sys.executable, "-I", str(tmp)], env=env)


def sed_fir_tap(metal: Path, edit: dict) -> None:
    """Dockerfile.vllm-tt-src's inline `sed -i s/old/new/` (first match per line, grep-asserted)."""
    f = metal / edit["file"]
    data = f.read_bytes().decode()
    if edit["old"] not in data:
        raise Refused("inline sed: anchor line moved")
    out = "".join(l.replace(edit["old"], edit["new"], 1) for l in data.splitlines(keepends=True))
    if out.count(edit["new"]) != edit["expect_count"]:
        raise Refused("inline sed: unexpected number of replaced lines")
    f.write_bytes(out.encode())


def copy_k_ops(metal: Path, k: dict) -> None:
    dest_root = metal / k["dest"]
    for op in k["ops"]:
        src = REPO / k["source"] / op
        if (dest_root / op).exists():
            shutil.rmtree(dest_root / op)
        shutil.copytree(src, dest_root / op, symlinks=True)
    # the lock pins every file of the K-op tree by sha256
    for rel, digest in k["files"].items():
        got = sha256_file(REPO / k["source"] / rel)
        if got != digest:
            raise Refused(f"K-op file {rel} hash mismatch: {got}")
    n = sum(1 for op in k["ops"] for _ in (REPO / k["source"] / op).rglob("*") if _.is_file())
    if n != len(k["files"]):
        raise Refused(f"K-op tree has {n} files, lock pins {len(k['files'])}")


def run_wire_scripts(metal: Path, work: Path, wire: dict, cache: Path) -> None:
    home = work / "wire-home"
    if home.exists():
        shutil.rmtree(home)
    (home / "wrap-3c").mkdir(parents=True)
    (home / "wrap-K").mkdir()
    tp = metal / wire["tp_file"]
    shutil.copyfile(tp, home / "wrap-3c/tp.py")
    env = {"HOME": str(home)}
    k1 = pinned_local(wire["k1"])
    run([sys.executable, "-I", str(k1)], env=env)
    # K2: the payload heredoc of the external project's wire-k2.sh, fetched by commit, pinned by sha256.
    k2 = wire["k2"]
    cached = cache / "wire-k2.sh"
    if not cached.exists() or sha256_file(cached) != k2["sha256"]:
        with urllib.request.urlopen(k2["url"], timeout=60) as r:
            cached.write_bytes(r.read())
    if sha256_file(cached) != k2["sha256"]:
        raise Refused("wire-k2.sh sha256 mismatch")
    text = cached.read_text()
    m = re.search(r"^python3 - <<'PYEOF'\n(.*?)^PYEOF\n", text, re.S | re.M)
    if not m:
        raise Refused("wire-k2.sh: payload heredoc not found")
    payload = work / "wire-k2-payload.py"
    payload.write_text(m.group(1))
    run([sys.executable, "-I", str(payload)], env=env)
    shutil.copyfile(home / "wrap-K/tp.py", tp)
    os.chmod(tp, int(wire["tp_mode"], 8))
    shutil.rmtree(home)


def run_0012(metal: Path, spec: dict) -> None:
    script = pinned_local(spec)
    run([sys.executable, "-I", str(script)], env={"WRAPPER": str(metal / spec["target"])})


def register_k_ops(builder: Path, spec: dict, work: Path) -> None:
    script = pinned_local(spec)
    ops = str(builder / spec["ops_dir"])
    exec_script(work, script.read_text(), [(spec["anchor"], "OPS = " + repr(ops))], {}, "register_k_ops_run")


def build_metal(work: Path, lock: dict, cache: Path) -> None:
    fork_repo, graft = make_graft_commit(cache, lock)
    metal = work / "metal"
    extract_archive(fork_repo, graft, metal, abbrev=lock["graft"]["archive_abbrev"])
    m = lock["metal"]
    # --- Dockerfile.vllm-tt-src, last layers
    for step in m["src_patches"]:
        apply_patch(metal, step)
    sed_fir_tap(metal, m["inline_sed"])
    # --- the overlay (0008, 0009, 0010), then 3c (0011)
    for step in m["overlay_patches"] + m["lever3c_patches"]:
        apply_patch(metal, step)
    # --- K1/K2: op trees, tp.py wiring, the packed wrapper
    copy_k_ops(metal, m["k_ops"])
    run_wire_scripts(metal, work, m["wire"], cache)
    run_0012(metal, m["wrapper_0012"])
    # --- the build container's tree, for the kernel .cpp copies made by each stage
    builder = work / "builder"
    extract_archive(fork_repo, graft, builder, abbrev=lock["graft"]["archive_abbrev"])
    b = lock["builder"]
    copy_k_ops(builder, {**m["k_ops"], "ops": b["k_ops_copied_into_container"]})
    register_k_ops(builder, b["register_k_ops"], work)
    for stage in b["stages"]:
        for step in stage["patches"]:
            apply_patch(builder, step)
        for c in stage.get("copies", []):
            src, dst = builder / c["from"], metal / c["to"]
            if c["kind"] == "dir":
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst, symlinks=True)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                os.chmod(dst, stat.S_IMODE(src.stat().st_mode))


def build_plugin(work: Path, lock: dict, cache: Path) -> None:
    pl = lock["plugin"]
    repo = fetch_commit(cache, "plugin", pl["repo"], pl["commit"])
    if git(repo, "rev-parse", pl["commit"] + "^{tree}") != pl["tree"]:
        raise Refused("plugin tree does not match the lock")
    dest = work / "plugin"
    dest.mkdir()
    idx = cache / "plugin.index"
    idx.unlink(missing_ok=True)
    env = {"GIT_DIR": str(repo), "GIT_INDEX_FILE": str(idx), "GIT_WORK_TREE": str(dest)}
    run(["git", "read-tree", pl["commit"]], env=env)
    run(["git", "checkout-index", "-a", "-f", f"--prefix={dest}/"], env=env)
    idx.unlink()
    for step in pl.get("patches", []):
        apply_patch(dest, step)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    ap.add_argument("--rebuild", action="store_true", help="ignore an up-to-date STAGED.json")
    args = ap.parse_args()
    os.umask(0o022)
    lock_bytes = args.lock.read_bytes()
    lock = json.loads(lock_bytes)
    lock_sha = sha256_bytes(lock_bytes)
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    cache = work / "cache"
    cache.mkdir(exist_ok=True)
    marker = work / "STAGED.json"
    expect = lock.get("expected_tree_sha256", {})

    if marker.exists() and not args.rebuild:
        done = json.loads(marker.read_text())
        if done.get("lock_sha256") == lock_sha and all(
                (work / n).is_dir() and tree_hash(work / n) == done["trees"][n] for n in ("metal", "plugin")):
            print(f"up to date: metal {done['trees']['metal']}\n            plugin {done['trees']['plugin']}")
            return 0
    marker.unlink(missing_ok=True)
    for n in ("metal", "plugin", "builder"):
        if (work / n).exists():
            shutil.rmtree(work / n)
    try:
        build_metal(work, lock, cache)
        build_plugin(work, lock, cache)
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    trees = {n: tree_hash(work / n) for n in ("metal", "plugin")}
    for n, want in ((k, v) for k, v in expect.items() if k in ("metal", "plugin")):
        if trees[n] != want:
            print(f"REFUSED: {n} tree hash {trees[n]} != lock {want}", file=sys.stderr)
            return 2
    marker.write_text(json.dumps({"lock_sha256": lock_sha, "trees": trees}, indent=1) + "\n")
    print(f"metal  {trees['metal']}\nplugin {trees['plugin']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
