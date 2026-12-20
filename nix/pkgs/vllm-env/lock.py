#!/usr/bin/env python3
"""Write wheels.json: the PyPI wheel behind every package in a pip venv.

Run it with the venv's own python, so the tags it matches are the venv's:

    <venv>/bin/python3 lock.py <venv>/lib/python3.12/site-packages wheels.json

For each *.dist-info in site-packages it reads the name and version
(METADATA) and the installed tag set (WHEEL `Tag:` lines), then asks PyPI for
the release's bdist_wheel whose filename expands to exactly that tag set
(match "tags").

A release with no such filename can still be the installed wheel: some
upstream wheels carry a WHEEL tag that differs from their filename. For those
the candidate wheels are downloaded and their RECORD is compared with the
installed dist-info's RECORD (match "content"). Every wheel file must hash
equal to the live file; live-only pip bookkeeping (dist-info and bin/ entries)
is ignored. A content match always carries a note saying so.

A package with neither match is an error: the script lists them and writes
nothing, so the lock never guesses an index.
"""

import csv
import io
import json
import os
import sys
import urllib.request
import zipfile

USER_AGENT = "tt-stack-pub-wheel-lock/1.0"


def read_dist_info(path):
    meta = {}
    with open(os.path.join(path, "METADATA"), encoding="utf-8") as f:
        for line in f:
            if line.strip() == "":
                break
            key, _, value = line.partition(":")
            if key in ("Name", "Version") and key not in meta:
                meta[key] = value.strip()
    tags = set()
    with open(os.path.join(path, "WHEEL"), encoding="utf-8") as f:
        for line in f:
            if line.startswith("Tag:"):
                tags.add(line[len("Tag:"):].strip())
    with open(os.path.join(path, "INSTALLER"), encoding="utf-8") as f:
        installer = f.read().strip()
    return meta["Name"], meta["Version"], tags, installer


def expand_filename_tags(filename):
    """Full python-abi-platform tags of a wheel filename (compressed sets expanded)."""
    stem = filename[: -len(".whl")]
    parts = stem.split("-")
    py, abi, plat = parts[-3], parts[-2], parts[-1]
    return {
        f"{p}-{a}-{q}"
        for p in py.split(".")
        for a in abi.split(".")
        for q in plat.split(".")
    }


def get(url, timeout, attempts=5):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except OSError as err:
            if attempt == attempts:
                raise
            print(f"retry {url}: {err}", file=sys.stderr)


def fetch_release(name, version):
    return json.loads(get(f"https://pypi.org/pypi/{name}/{version}/json", 20))


def wheel_record(data):
    """(path -> 'sha256=...') for every file of a wheel, from its own RECORD."""
    z = zipfile.ZipFile(io.BytesIO(data))
    rec = [n for n in z.namelist() if n.endswith(".dist-info/RECORD")][0]
    out = {}
    for p, h, _ in csv.reader(io.StringIO(z.read(rec).decode("utf-8"))):
        out[p] = h
    return out


def live_record(path):
    out = {}
    with open(os.path.join(path, "RECORD"), encoding="utf-8", newline="") as f:
        for p, h, _ in csv.reader(f):
            out[p] = h
    return out


def is_pip_bookkeeping(p):
    return ".dist-info/" in p or p.startswith("../../../bin/")


def content_matches(wheel_rec, live):
    """True when every file of the wheel is installed with the same hash.

    Returns (ok, matched_count). Wheel RECORD lines for RECORD itself and
    bytecode are skipped; live-only entries must be pip bookkeeping.
    """
    wanted = {
        p: h
        for p, h in wheel_rec.items()
        if not p.endswith("/RECORD") and not p.endswith(".pyc") and "__pycache__" not in p
    }
    for p, h in wanted.items():
        if live.get(p) != h:
            return False, 0
    extra = [
        p
        for p in live
        if p not in wheel_rec
        and not is_pip_bookkeeping(p)
        and not p.endswith(".pyc")
        and "__pycache__" not in p
    ]
    if extra:
        return False, 0
    return True, len(wanted)


def main():
    site, out = sys.argv[1], sys.argv[2]
    dists = sorted(d for d in os.listdir(site) if d.endswith(".dist-info"))
    locked = []
    unmatched = []
    for d in dists:
        path = os.path.join(site, d)
        name, version, tags, installer = read_dist_info(path)
        print(f"{name}=={version}", file=sys.stderr)
        if installer != "pip":
            unmatched.append(f"{name}=={version}: INSTALLER is {installer!r}, not pip")
            continue
        if not tags:
            unmatched.append(f"{name}=={version}: no WHEEL Tag lines")
            continue
        release = fetch_release(name, version)
        bdist = [f for f in release["urls"] if f["packagetype"] == "bdist_wheel"]
        by_tags = [f for f in bdist if expand_filename_tags(f["filename"]) == tags]
        if len(by_tags) == 1:
            f = by_tags[0]
            locked.append(
                {
                    "name": name,
                    "version": version,
                    "filename": f["filename"],
                    "url": f["url"],
                    "sha256": f["digests"]["sha256"],
                    "match": "tags",
                }
            )
            continue
        if len(by_tags) > 1:
            unmatched.append(
                f"{name}=={version}: {len(by_tags)} PyPI wheels match "
                f"{sorted(tags)}: {[c['filename'] for c in by_tags]}"
            )
            continue
        # No filename-tag match: content match against the installed RECORD.
        live = live_record(path)
        found = []
        for f in bdist:
            if "x86_64" not in f["filename"] and "any" not in f["filename"]:
                continue
            print(f"  content check {f['filename']}", file=sys.stderr)
            data = get(f["url"], 600)
            ok, n = content_matches(wheel_record(data), live)
            if ok:
                found.append((f, n))
        if len(found) != 1:
            wheels = [f["filename"] for f in bdist]
            unmatched.append(
                f"{name}=={version}: no PyPI wheel with tags {sorted(tags)} and "
                f"{len(found)} content match(es); PyPI has {wheels}"
            )
            continue
        f, n = found[0]
        filenames = sorted(expand_filename_tags(f["filename"]))
        locked.append(
            {
                "name": name,
                "version": version,
                "filename": f["filename"],
                "url": f["url"],
                "sha256": f["digests"]["sha256"],
                "match": "content",
                "note": (
                    f"filename tags {filenames} != installed WHEEL tags "
                    f"{sorted(tags)}; {n} RECORD entries match the live files"
                ),
            }
        )
    if unmatched:
        for line in unmatched:
            print(line, file=sys.stderr)
        print(f"{len(unmatched)} package(s) without a unique PyPI wheel; nothing written", file=sys.stderr)
        sys.exit(1)
    locked.sort(key=lambda w: w["name"].lower())
    with open(out, "w", encoding="utf-8") as f:
        json.dump(locked, f, indent=2)
        f.write("\n")
    print(f"wrote {len(locked)} wheels to {out}")


if __name__ == "__main__":
    main()
