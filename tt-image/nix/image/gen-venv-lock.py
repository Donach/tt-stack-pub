#!/usr/bin/env python3
"""Stage 3 generator: classify the prod image's venv packages and pin the wheels they came from.

    gen-venv-lock.py --dists DIR --base-site-packages DIR \
        --inventory-out images/pk3r-b0332226/venv-inventory.tsv \
        --lock-out nix/image/venv-lock.json [--cache DIR]

--dists              a directory holding the image's `*.dist-info` directories (copied from the flattened
                     prod rootfs, /opt/venv/lib/python3.10/site-packages; licenses/ may be left out)
--base-site-packages the release base's own site-packages (the unpacked base rootfs), for class (a)

Classes: (a) in the release base unchanged (METADATA and RECORD byte-equal), (b) installed from an index
wheel (uv, no direct_url.json, no uv_build.json), (c) built from source (uv_build.json: vllm from its PyPI
sdist, the editable vllm-tt-plugin), (d) ttnn (stage 2).

For every class (b) package the exact wheel file is found by the tag set the image's WHEEL file records
(a package published as several cp310 wheels has several candidate files; the tag set picks one), on PyPI or,
for `+cpu` local versions, on download.pytorch.org/whl/cpu. The wheel is downloaded, its sha256 taken, and its
own RECORD compared with the image's RECORD: any path the wheel lists must be listed with the same hash and
size. A mismatch is a hard error. Nothing is substituted.

Also pinned: uv itself (the image ran `pip install uv`, so the uv that built the venv is the PyPI wheel
version recorded in /usr/local/lib/python3.10/dist-packages/uv-*.dist-info, not the base's), the vllm sdist,
and the pure-Python build helpers the isolated build environments of `uv pip install` fetched (newest
release satisfying the project's constraint as of the install time recorded in uv_cache.json).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import io
import json
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

PYTORCH_CPU = "https://download.pytorch.org/whl/cpu"
SOURCE_BUILT = {"vllm", "vllm-tt-plugin"}
# 2026-09-05T10:46:10Z, uv_cache.json of vllm_tt_plugin-0.1.0.dist-info (secs_since_epoch 1788603970)
AS_OF = "2026-09-05T10:46:10Z"
# (name, constraint) build helpers: the build-system.requires of vllm 0.26.0 and vllm-tt-plugin that the
# isolated environment resolved. torch, ninja, packaging, jinja2, cmake: provided by the venv.
BUILD_HELPERS = [
    ("setuptools", ">=77.0.3,<81"),
    ("setuptools-scm", ">=8.0"),
    ("setuptools-rust", ">=1.9.0"),
    ("wheel", ""),
    # runtime requirements of the above that the venv does not carry (the generator lists any it misses)
    ("vcs-versioning", ">=2.3.2,<3"),
    ("semantic-version", ">=2.8.2,<3"),
]
UV_VERSION_FROM = "uv"  # dist-info name under the prod rootfs usr/local/lib/python3.10/dist-packages


def norm(n: str) -> str:
    return re.sub(r"[-_.]+", "-", n).lower()


def http(url: str, tries: int = 5) -> bytes:
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "tt-image-lock/1"}), timeout=120) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))
    raise AssertionError


def meta_field(text: str, key: str) -> str:
    for line in text.splitlines():
        if line.startswith(key + ": "):
            return line[len(key) + 2 :]
        if not line:
            break
    return ""


def expand_tags(py: str, abi: str, plat: str) -> set[str]:
    return {f"{p}-{a}-{t}" for p in py.split(".") for a in abi.split(".") for t in plat.split(".")}


def wheel_tags(filename: str) -> set[str]:
    stem = filename[: -len(".whl")]
    parts = stem.split("-")
    return expand_tags(parts[-3], parts[-2], parts[-1])


def read_dist(d: Path) -> dict:
    def rd(n):
        p = d / n
        return p.read_text() if p.exists() else None

    meta = rd("METADATA") or ""
    wheel = rd("WHEEL") or ""
    return {
        "dir": d.name,
        "name": meta_field(meta, "Name"),
        "version": meta_field(meta, "Version"),
        "installer": (rd("INSTALLER") or "").strip(),
        "requested": (d / "REQUESTED").exists(),
        "direct_url": (rd("direct_url.json") or "").strip(),
        "uv_build": (d / "uv_build.json").exists(),
        "tags": set().union(*[expand_tags(*l[5:].strip().split("-")) for l in wheel.splitlines() if l.startswith("Tag: ")]) if "Tag: " in wheel else set(),
        "record": rd("RECORD") or "",
        "meta": meta,
    }


def parse_record(text: str) -> dict[str, tuple[str, str]]:
    out = {}
    for row in csv.reader(io.StringIO(text)):
        if len(row) >= 3 and row[0]:
            out[row[0]] = (row[1], row[2])
    return out


def pypi_files(name: str, version: str) -> list[dict]:
    j = json.loads(http(f"https://pypi.org/pypi/{name}/{version}/json"))
    return [
        {"filename": u["filename"], "url": u["url"], "sha256": u["digests"]["sha256"], "size": u["size"], "yanked": u.get("yanked", False), "index": "pypi"}
        for u in j["urls"]
        if u["packagetype"] == "bdist_wheel"
    ]


_pt_cache: dict[str, str] = {}


def pytorch_files(name: str, version: str) -> list[dict]:
    if name not in _pt_cache:
        _pt_cache[name] = http(f"{PYTORCH_CPU}/{name}/").decode()
    out = []
    for m in re.finditer(r'href="([^"#]+\.whl)#sha256=([0-9a-f]{64})"', _pt_cache[name]):
        href, sha = m.groups()
        fn = urllib.request.unquote(href.rsplit("/", 1)[-1])
        if fn.startswith(f"{name}-{version}-"):
            # the index links to its CDN host; the canonical, stable URL is the index's own
            url = f"{PYTORCH_CPU}/{href.rsplit('/', 1)[-1]}"
            out.append({"filename": fn, "url": url, "sha256": sha, "size": None, "yanked": False, "index": "pytorch-cpu"})
    return out


def fetch(url: str, sha256: str, cache: Path, filename: str) -> bytes:
    p = cache / sha256
    if p.exists():
        data = p.read_bytes()
    else:
        data = http(url)
        p.write_bytes(data)
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        p.unlink(missing_ok=True)
        raise SystemExit(f"{filename}: downloaded sha256 {got} != index {sha256}")
    return data


def verify_against_record(dist: dict, wheel_bytes: bytes) -> tuple[int, int]:
    """Every path the wheel's RECORD lists as importable content must appear in the image RECORD with the same
    hash and size. Returns (compared, skipped). `*.data/scripts` entries (rewritten shebangs) and
    `*.dist-info/RECORD` are skipped; `*.data/{purelib,platlib}/x` is `x` in the image."""
    z = zipfile.ZipFile(io.BytesIO(wheel_bytes))
    rec_name = next(n for n in z.namelist() if n.count("/") == 1 and n.endswith(".dist-info/RECORD"))
    wrec = parse_record(z.read(rec_name).decode())
    img = parse_record(dist["record"])
    di_img = dist["dir"]
    di_whl = rec_name.split("/")[0]
    compared = skipped = 0
    bad = []
    for path, (h, size) in wrec.items():
        if path.endswith("/RECORD") or not h:
            skipped += 1
            continue
        ip = path
        if path.startswith(di_whl + "/"):
            ip = di_img + path[len(di_whl) :]
        elif ".data/" in path.split("/")[0] + "/":
            kind = path.split("/")[1]
            if kind in ("purelib", "platlib"):
                ip = "/".join(path.split("/")[2:])
            else:
                skipped += 1
                continue
        # uv writes the *.dist-info of a normalised name; accept either spelling
        if ip not in img:
            bad.append(f"{path}: not in image RECORD")
        elif img[ip] != (h, size):
            bad.append(f"{path}: wheel {h} {size} image {img[ip]}")
        compared += 1
    if bad:
        raise SystemExit(f"{dist['name']} {dist['version']}: wheel contents differ from the image RECORD:\n  " + "\n  ".join(bad[:10]))
    return compared, skipped


def pick(dist: dict, cands: list[dict]) -> dict:
    want = dist["tags"]
    hit = [c for c in cands if wheel_tags(c["filename"]) == want]
    if len(hit) != 1:
        raise SystemExit(f"{dist['name']}=={dist['version']}: image tags {sorted(want)}; candidates {[c['filename'] for c in cands]}; matched {len(hit)}")
    return hit[0]


def pin_one(dist: dict, cache: Path) -> dict:
    name, ver = dist["name"], dist["version"]
    if "+" in ver:
        base_ver = ver
        cands = pytorch_files(norm(name), ver)
    else:
        cands = pypi_files(name, ver)
    c = pick(dist, cands)
    data = fetch(c["url"], c["sha256"], cache, c["filename"])
    compared, skipped = verify_against_record(dist, data)
    return {
        "name": norm(name),
        "version": ver,
        "file": c["filename"],
        "url": c["url"],
        "sha256": c["sha256"],
        "size": len(data),
        "index": c["index"],
        "record_paths_compared": compared,
    }


def ver_key(v: str):
    return tuple(int(x) if x.isdigit() else x for x in re.split(r"[.]", re.sub(r"(\d+)", r".\1.", v).replace("..", ".").strip(".")))


def helper_pin(name: str, constraint: str, cache: Path) -> dict:
    """Newest final release satisfying `constraint` (a >=,< pair, numeric) uploaded before AS_OF, with a pure (none-any) wheel."""
    j = json.loads(http(f"https://pypi.org/pypi/{name}/json"))
    lo = hi = None
    for part in [p for p in constraint.split(",") if p]:
        m = re.match(r"(>=|<)(.+)", part)
        if m and m.group(1) == ">=":
            lo = m.group(2)
        elif m:
            hi = m.group(2)
    best = None
    for v, files in j["releases"].items():
        if not re.fullmatch(r"\d+(\.\d+)*", v):
            continue
        if lo and ver_key(v) < ver_key(lo):
            continue
        if hi and ver_key(v) >= ver_key(hi):
            continue
        for f in files:
            if f["packagetype"] == "bdist_wheel" and f["filename"].endswith("-none-any.whl") and not f.get("yanked") and f["upload_time_iso_8601"] <= AS_OF:
                if best is None or ver_key(v) > ver_key(best[0]):
                    best = (v, f)
    if not best:
        raise SystemExit(f"no helper release for {name}{constraint}")
    v, f = best
    data = fetch(f["url"], f["digests"]["sha256"], cache, f["filename"])
    return {"name": norm(name), "version": v, "file": f["filename"], "url": f["url"], "sha256": f["digests"]["sha256"], "size": len(data), "uploaded": f["upload_time_iso_8601"], "constraint": constraint or "any"}


def requires_of(wheel_path: Path) -> list[str]:
    z = zipfile.ZipFile(wheel_path)
    n = next(x for x in z.namelist() if x.count("/") == 1 and x.endswith(".dist-info/METADATA"))
    return [l[15:] for l in z.read(n).decode().splitlines() if l.startswith("Requires-Dist: ")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dists", required=True, type=Path)
    ap.add_argument("--base-site-packages", required=True, type=Path)
    ap.add_argument("--uv-dist-info", required=True, type=Path, help="prod rootfs usr/local/lib/python3.10/dist-packages/uv-*.dist-info")
    ap.add_argument("--inventory-out", required=True, type=Path)
    ap.add_argument("--lock-out", required=True, type=Path)
    ap.add_argument("--cache", type=Path, default=Path("/tmp/venv-lock-cache"))
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)

    dists = [read_dist(d) for d in sorted(a.dists.glob("*.dist-info"))]
    rows, todo = [], []
    for d in dists:
        base_dir = a.base_site_packages / d["dir"]
        in_base = "absent"
        if base_dir.is_dir():
            same = (base_dir / "RECORD").read_text() == d["record"] and (base_dir / "METADATA").read_text() == d["meta"]
            in_base = "same" if same else "differs"
        n = norm(d["name"])
        if n == "ttnn":
            cls, src = "d", "stage2 (ttnn wheel built from the stage-1 tree)"
        elif in_base == "same":
            cls, src = "a", "release base layers"
        elif n in SOURCE_BUILT:
            cls = "c"
            src = "PyPI sdist vllm-%s, VLLM_TARGET_DEVICE=empty" % d["version"].split("+")[0] if n == "vllm" else "editable install of /opt/vllm-tt-plugin (stage-1 plugin tree)"
        else:
            cls, src = "b", ""
            todo.append(d)
        d.update(cls=cls, src=src, in_base=in_base)

    print(f"{len(dists)} dist-infos; class b to pin: {len(todo)}", file=sys.stderr)
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        pins = list(ex.map(lambda d: pin_one(d, a.cache), todo))
    pin_by_dir = {d["dir"]: p for d, p in zip(todo, pins)}
    for d in todo:
        p = pin_by_dir[d["dir"]]
        d["src"] = f'{p["index"]} {p["file"]}'

    with a.inventory_out.open("w") as f:
        f.write("# dist-info\tname\tversion\tclass\tinstaller\trequested\tin_base\trecord_rows\tdirect_url\tsource\n")
        for d in dists:
            f.write("\t".join([d["dir"], d["name"], d["version"], d["cls"], d["installer"] or "-", "yes" if d["requested"] else "no", d["in_base"], str(len(parse_record(d["record"]))), d["direct_url"] or "-", d["src"]]) + "\n")
    counts = {c: sum(1 for d in dists if d["cls"] == c) for c in "abcd"}

    # uv
    uvd = read_dist(a.uv_dist_info)
    uv_files = pypi_files("uv", uvd["version"])
    uv_pin = pick(uvd, uv_files)
    uv_data = fetch(uv_pin["url"], uv_pin["sha256"], a.cache, uv_pin["filename"])
    uv_pin = {"name": "uv", "version": uvd["version"], "file": uv_pin["filename"], "url": uv_pin["url"], "sha256": uv_pin["sha256"], "size": len(uv_data)}

    # vllm sdist
    j = json.loads(http("https://pypi.org/pypi/vllm/0.26.0/json"))
    sd = next(u for u in j["urls"] if u["packagetype"] == "sdist")
    sdist = {"name": "vllm", "version": "0.26.0", "file": sd["filename"], "url": sd["url"], "sha256": sd["digests"]["sha256"], "size": sd["size"]}

    helpers = [helper_pin(n, c, a.cache) for n, c in BUILD_HELPERS]
    # their own runtime requirements, so a missing one is loud here and not at build time
    in_venv = {norm(d["name"]) for d in dists}
    need = []
    for h in helpers:
        for r in requires_of(a.cache / h["sha256"]) if zipfile.is_zipfile(a.cache / h["sha256"]) else []:
            if ";" in r and "extra ==" in r:
                continue
            m = re.match(r"([A-Za-z0-9_.-]+)", r)
            nn = norm(m.group(1))
            if nn in in_venv or nn in {x["name"] for x in helpers}:
                continue
            need.append(f'{h["name"]} requires {r}')

    # uv records the mtime of the plugin checkout in uv_cache.json; the build sets the same mtime on its copy
    ucj = next(d for d in dists if norm(d["name"]) == "vllm-tt-plugin")
    ts = json.loads((a.dists / ucj["dir"] / "uv_cache.json").read_text())["timestamp"]

    lock = {
        "schema": 1,
        "plugin_mtime": f'{ts["secs_since_epoch"]}.{ts["nanos_since_epoch"]:09d}',
        "image": "vllm-tt:k2-mr-pk3r",
        "python": "3.10",
        "as_of": AS_OF,
        "counts": counts,
        "uv": uv_pin,
        "vllm_sdist": sdist,
        "build_helpers": helpers,
        "build_helper_unmet_requirements": need,
        "wheels": sorted(pins, key=lambda p: p["name"]),
    }
    a.lock_out.write_text(json.dumps(lock, indent=1, sort_keys=False) + "\n")
    print(f"counts {counts}", file=sys.stderr)
    for n in need:
        print("NOTE", n, file=sys.stderr)


if __name__ == "__main__":
    main()
