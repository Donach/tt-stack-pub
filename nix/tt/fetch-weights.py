#!/usr/bin/env python3
"""Download one pinned Hugging Face checkpoint into a directory and check every file.

Usage: fetch-weights.py --manifest weights.json --repo tt --dir DIR

- The manifest (weights.json) gives the repository, the commit and the hash of each file.
- The token is optional. If the environment has HF_TOKEN_FILE, the script reads the token
  from that file. The script never prints the token.
- For a repository with "only_shards_with_prefix", the script downloads the "always" files,
  reads model.safetensors.index.json and downloads only the shards that hold a tensor with
  that prefix (for the MTP head: "mtp.").
- When all files are present with the correct size and DIR has the marker for this commit,
  the script does nothing.
- After a download, the script checks the sha256 (large files) or the git blob id (small
  files). A file with a wrong hash is deleted and the script fails.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

MARKER = ".tt-stack-pub-revision"


def log(msg):
    print(f"tt-prefill-weights: {msg}", flush=True)


def file_ok_hash(path: Path, entry: dict) -> bool:
    if "sha256" in entry:
        h = hashlib.sha256()
    else:
        h = hashlib.sha1()
        h.update(b"blob %d\0" % path.stat().st_size)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == entry.get("sha256", entry.get("git_sha1"))


def file_ok_size(path: Path, entry: dict) -> bool:
    return path.is_file() and path.stat().st_size == entry["size"]


def wanted_files(spec: dict, root: Path) -> list:
    files = spec["files"]
    prefix = spec.get("only_shards_with_prefix")
    if not prefix:
        return sorted(files)
    names = list(spec["always"])
    index = root / "model.safetensors.index.json"
    with open(index) as f:
        wmap = json.load(f)["weight_map"]
    shards = sorted({v for k, v in wmap.items() if k.startswith(prefix)})
    if not shards:
        raise SystemExit(f"tt-prefill-weights: no tensor starts with '{prefix}' in {index}")
    log(f"tensors '{prefix}*' are in {', '.join(shards)}")
    return names + shards


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()

    spec = json.load(open(a.manifest))["repos"][a.repo]
    repo, rev = spec["repo"], spec["revision"]
    root = Path(a.dir)
    root.mkdir(parents=True, exist_ok=True)
    marker = root / MARKER
    files = spec["files"]

    token = None
    tf = os.environ.get("HF_TOKEN_FILE")
    if tf:
        token = Path(tf).read_text().strip() or None

    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    def get(name):
        entry = files[name]
        dst = root / name
        if file_ok_size(dst, entry):
            return  # the full hash check below covers it
        log(f"download {repo}@{rev[:12]} {name} ({entry['size']} bytes)")
        try:
            hf_hub_download(repo_id=repo, filename=name, revision=rev, local_dir=str(root), token=token)
        except (GatedRepoError, RepositoryNotFoundError) as e:
            raise SystemExit(
                f"tt-prefill-weights: Hugging Face refused {repo}: {type(e).__name__}. The repository is gated: "
                "log in on huggingface.co, accept the terms on the model page, create a read token and set "
                "services.tt-stack-pub.tt-prefill.huggingface.tokenFile to a file that holds it."
            )
        if not file_ok_size(dst, entry):
            dst.unlink(missing_ok=True)
            raise SystemExit(f"tt-prefill-weights: {name} does not have the pinned size, deleted")

    # The fast path: the marker names this commit and every file has its size.
    if marker.is_file() and marker.read_text().strip() == f"{repo}@{rev}":
        try:
            need = wanted_files(spec, root)
            if all(file_ok_size(root / n, files[n]) for n in need):
                log(f"{repo}@{rev[:12]} is complete in {root}")
                return
        except (OSError, ValueError, KeyError):
            pass
        marker.unlink()

    if spec.get("only_shards_with_prefix"):
        for n in spec["always"]:
            get(n)
    for n in wanted_files(spec, root):
        get(n)
    # Check the full hash once for every file, also for files from an earlier partial run.
    for n in wanted_files(spec, root):
        if not file_ok_hash(root / n, files[n]):
            (root / n).unlink(missing_ok=True)
            raise SystemExit(f"tt-prefill-weights: {n} does not match the pinned hash, deleted")
    marker.write_text(f"{repo}@{rev}\n")
    log(f"{repo}@{rev[:12]} is complete and checked in {root}")


if __name__ == "__main__":
    sys.exit(main())
