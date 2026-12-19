#!/usr/bin/env python3
"""Assemble an OCI image from the digest-pinned release base layers plus Nix-built trees.

Stdlib only (plus the `zstd` CLI for the base layers). Run by nix/image/image.nix:

    mkimage.py SPEC.json OUT_DIR

Why a layer writer and not dockerTools (full reasoning in nix/image/STAGE4.md):
  * the base layers must stay byte-identical to the prod image's (same diff_ids), and dockerTools'
    `fromImage` expects a docker-archive it can re-tar, and always adds its own layer/config shape
    and /nix/store paths;
  * the new layers are an overlay of plain trees onto a rootfs, with whiteouts for what the stages
    removed and numeric root:root ownership: a hundred lines of tarfile.

Output: an OCI image layout directory (oci-layout, index.json, manifest.json, blobs/sha256/*) that
`tar -C OUT -c . | docker load` accepts, the same shape as the prod archive. Layers are
uncompressed tars, so a layer's blob digest is its diff_id.

Determinism: entries are sorted, every mtime is the spec's epoch, uid/gid come from the spec's
directory table (files are root:root), uname/gname are empty, the tar format is fixed.
"""
import hashlib
import json
import os
import stat
import subprocess
import sys
import tarfile
import time

CHUNK = 1 << 20


def die(msg):
    sys.exit("mkimage.py: " + msg)


class HashingWriter:
    def __init__(self, f):
        self.f = f
        self.h = hashlib.sha256()
        self.n = 0

    def write(self, b):
        self.h.update(b)
        self.n += len(b)
        return self.f.write(b)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def iso(epoch):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def sortkey(p):
    return p.encode("utf-8", "surrogateescape").split(b"/")


class Layer:
    """Union of mounts -> entries, filtered against the base rootfs, written as one tar."""

    def __init__(self, spec, base_root, dir_meta, epoch):
        self.spec, self.base, self.dir_meta, self.epoch = spec, base_root, dir_meta, epoch
        self.entries = {}  # image path -> dict(type, src, mode, uid, gid, link)

    def tree_of(self, path):
        best = None
        for root, t in self.dir_meta["trees"].items():
            if path == root or path.startswith(root + "/"):
                if best is None or len(root) > len(best[0]):
                    best = (root, t)
        return best[1] if best else None

    def dir_attrs(self, path):
        """(mode, uid, gid) of a directory the base does not have: the prod layers' table, else 0755 root."""
        t = self.tree_of(path)
        if t is None:
            return 0o755, 0, 0
        d = t["exceptions"].get(path) or t["default"]
        return d["mode"], d["uid"], d["gid"]

    def file_mode(self, path, is_exec):
        """Regular-file mode the prod layers recorded (the store keeps only the exec bit): the tree's table, else 0644/0755."""
        t = self.tree_of(path)
        if t is None:
            return 0o755 if is_exec else 0o644
        m = t["file_exceptions"].get(path)
        return m if m is not None else t["file_default"]["exec" if is_exec else "plain"]

    def base_fix(self, path):
        """The prod layers re-created this base directory with another mode/owner: (mode, uid, gid) or None."""
        t = self.tree_of(path)
        d = t["basefix"].get(path) if t else None
        return (d["mode"], d["uid"], d["gid"]) if d else None

    def add_mounts(self):
        for m in self.spec.get("mounts", []):
            src, dest = m["src"], m["dest"].rstrip("/")
            exclude = tuple(m.get("exclude", []))
            for dirpath, dirnames, filenames in os.walk(src, followlinks=False):
                dirnames.sort()
                rel = os.path.relpath(dirpath, src)
                reldir = "" if rel == "." else "/" + rel
                for n in dirnames + sorted(filenames):
                    full = os.path.join(dirpath, n)
                    ip = dest + reldir + "/" + n
                    if any(ip == e or ip.startswith(e + "/") for e in exclude):
                        continue
                    st = os.lstat(full)
                    if stat.S_ISDIR(st.st_mode):
                        self.entries[ip] = {"type": "d"}
                    elif stat.S_ISLNK(st.st_mode):
                        self.entries[ip] = {"type": "l", "link": os.readlink(full)}
                    elif stat.S_ISREG(st.st_mode):
                        self.entries[ip] = {"type": "f", "src": full, "exec": bool(st.st_mode & 0o111)}
                    else:
                        die("unsupported file type: " + full)
                if reldir == "" and dest not in ("",):
                    self.entries.setdefault(dest, {"type": "d"})
        for p, mode in self.spec.get("fileModes", {}).items():
            if p not in self.entries or self.entries[p]["type"] != "f":
                die("fileModes names a path that is not a file in the layer: " + p)
            self.entries[p]["mode"] = mode
        for p in self.spec.get("dirs", []):
            self.entries.setdefault(p, {"type": "d"})
        # every parent of an entry exists as a directory entry
        for p in list(self.entries):
            q = os.path.dirname(p)
            while q not in ("", "/"):
                self.entries.setdefault(q, {"type": "d"})
                q = os.path.dirname(q)

    def base_path(self, ip):
        return self.base + ip

    def filter_against_base(self):
        """Drop what the base already has (same content, exec bit, link target) and add whiteouts."""
        out = {}
        for p, e in self.entries.items():
            bp = self.base_path(p)
            exists = os.path.lexists(bp)
            if e["type"] == "d":
                if exists and os.path.isdir(bp) and not os.path.islink(bp):
                    f = self.base_fix(p)
                    if f is not None:  # prod's layers re-created this base directory with another mode
                        out[p] = {"type": "d", "mode": f[0], "uid": f[1], "gid": f[2]}
                    continue  # otherwise the base's directory (and its mode) stays
                if exists:
                    out[os.path.dirname(p) + "/.wh." + os.path.basename(p)] = {"type": "w"}
                a = self.dir_attrs(p)
                out[p] = {"type": "d", "mode": a[0], "uid": a[1], "gid": a[2]}
            elif e["type"] == "l":
                if exists and os.path.islink(bp) and os.readlink(bp) == e["link"]:
                    continue
                if exists and (os.path.isdir(bp) and not os.path.islink(bp)):
                    out[os.path.dirname(p) + "/.wh." + os.path.basename(p)] = {"type": "w"}
                out[p] = {"type": "l", "link": e["link"], "mode": 0o777, "uid": 0, "gid": 0}
            else:
                mode = e["mode"] if "mode" in e else self.file_mode(p, e["exec"])
                if exists and os.path.isfile(bp) and not os.path.islink(bp):
                    bst = os.stat(bp)
                    if (bool(bst.st_mode & 0o111) == bool(mode & 0o111) and mode in (0o644, 0o755)
                            and bst.st_size == os.stat(e["src"]).st_size
                            and sha256_file(bp) == sha256_file(e["src"])):
                        continue
                elif exists and os.path.isdir(bp) and not os.path.islink(bp):
                    out[os.path.dirname(p) + "/.wh." + os.path.basename(p)] = {"type": "w"}
                out[p] = {"type": "f", "src": e["src"], "mode": mode, "uid": 0, "gid": 0}
        # whiteouts: base paths under a managed root that the union no longer has
        for root in self.spec.get("managed", []):
            def walk(ip):
                bp = self.base_path(ip)
                for n in sorted(os.listdir(bp)):
                    c = ip + "/" + n
                    if c in self.entries:
                        if self.entries[c]["type"] == "d" and os.path.isdir(self.base_path(c)) \
                                and not os.path.islink(self.base_path(c)):
                            walk(c)
                    else:
                        out[ip + "/.wh." + n] = {"type": "w"}
            if os.path.isdir(self.base_path(root)):
                walk(root)
        self.out = out

    def write(self, blobdir):
        tmp = os.path.join(blobdir, "layer.tmp")
        with open(tmp, "wb") as raw:
            hw = HashingWriter(raw)
            tf = tarfile.open(fileobj=hw, mode="w|", format=tarfile.GNU_FORMAT)
            for p in sorted(self.out, key=sortkey):
                e = self.out[p]
                ti = tarfile.TarInfo(p.lstrip("/") + ("/" if e["type"] == "d" else ""))
                ti.mtime = self.epoch
                ti.uid = ti.gid = 0
                ti.uname = ti.gname = ""
                if e["type"] == "d":
                    ti.type, ti.mode, ti.uid, ti.gid = tarfile.DIRTYPE, e["mode"], e["uid"], e["gid"]
                    tf.addfile(ti)
                elif e["type"] == "w":
                    ti.type, ti.mode, ti.size = tarfile.REGTYPE, 0o644, 0
                    tf.addfile(ti)
                elif e["type"] == "l":
                    ti.type, ti.mode, ti.linkname = tarfile.SYMTYPE, 0o777, e["link"]
                    tf.addfile(ti)
                else:
                    ti.type, ti.mode = tarfile.REGTYPE, e["mode"]
                    ti.size = os.stat(e["src"]).st_size
                    with open(e["src"], "rb") as f:
                        tf.addfile(ti, f)
            tf.close()
        digest = hw.h.hexdigest()
        os.rename(tmp, os.path.join(blobdir, digest))
        counts = {}
        for e in self.out.values():
            counts[e["type"]] = counts.get(e["type"], 0) + 1
        return digest, hw.n, counts


def main():
    if len(sys.argv) != 3:
        die("usage: mkimage.py SPEC.json OUT_DIR")
    spec = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    epoch = int(spec["epoch"])
    blobs = os.path.join(out, "blobs", "sha256")
    os.makedirs(blobs)
    prod = json.load(open(spec["prodConfig"]))
    dir_meta = json.load(open(spec["dirMeta"]))
    prod_diffs = prod["rootfs"]["diff_ids"]

    # 1. base layers: decompress, and demand the prod image's diff_ids
    diff_ids, sizes = [], []
    for i, bl in enumerate(spec["baseLayers"]):
        digest = prod_diffs[i].split(":", 1)[1]
        dest = os.path.join(blobs, digest)
        if os.path.exists(dest):  # the same empty layer twice
            diff_ids.append("sha256:" + digest)
            sizes.append(os.path.getsize(dest))
            continue
        h = hashlib.sha256()
        n = 0
        with open(dest + ".tmp", "wb") as f:
            p = subprocess.Popen(["zstd", "-dc", "--", bl["blob"]], stdout=subprocess.PIPE)
            for b in iter(lambda: p.stdout.read(CHUNK), b""):
                h.update(b)
                f.write(b)
                n += len(b)
            if p.wait() != 0:
                die("zstd failed on " + bl["blob"])
        if h.hexdigest() != digest:
            die("base layer %d decompresses to %s, prod diff_id is %s" % (i, h.hexdigest(), digest))
        os.rename(dest + ".tmp", dest)
        diff_ids.append("sha256:" + digest)
        sizes.append(n)
        print("base layer %2d  %s  %d bytes == prod diff_id" % (i, digest[:12], n), flush=True)

    # 2. new layers
    history = prod["history"][: spec["baseHistoryEntries"]]
    for ly in spec["layers"]:
        L = Layer(ly, spec["baseRootfs"], dir_meta, epoch)
        L.add_mounts()
        L.filter_against_base()
        digest, size, counts = L.write(blobs)
        print("layer %-10s %s  %d bytes  %s" % (ly["name"], digest[:12], size, counts), flush=True)
        diff_ids.append("sha256:" + digest)
        sizes.append(size)
        history.append({"created": iso(epoch), "created_by": ly["createdBy"], "comment": "nix/image/image.nix"})

    # 3. config: the prod config's runtime section verbatim, the new rootfs and history
    cfg = {k: v for k, v in prod.items() if k not in ("rootfs", "history", "created")}
    cfg["created"] = iso(epoch)
    cfg["history"] = history
    cfg["rootfs"] = {"type": "layers", "diff_ids": diff_ids}
    cfg_bytes = json.dumps(cfg, separators=(",", ":"), ensure_ascii=False).encode()
    cfg_digest = hashlib.sha256(cfg_bytes).hexdigest()
    open(os.path.join(blobs, cfg_digest), "wb").write(cfg_bytes)

    layer_descs = [{"mediaType": "application/vnd.oci.image.layer.v1.tar", "digest": d, "size": s}
                   for d, s in zip(diff_ids, sizes)]
    manifest = {"schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
                "config": {"mediaType": "application/vnd.oci.image.config.v1+json",
                           "digest": "sha256:" + cfg_digest, "size": len(cfg_bytes)},
                "layers": layer_descs}
    m_bytes = json.dumps(manifest, separators=(",", ":")).encode()
    m_digest = hashlib.sha256(m_bytes).hexdigest()
    open(os.path.join(blobs, m_digest), "wb").write(m_bytes)

    tag = spec["tag"]
    # the prod chain's shape: index.json -> OCI index (the image id) -> linux/amd64 manifest -> config
    inner = {"schemaVersion": 2, "mediaType": "application/vnd.oci.image.index.v1+json",
             "manifests": [{"mediaType": "application/vnd.oci.image.manifest.v1+json",
                            "digest": "sha256:" + m_digest, "size": len(m_bytes),
                            "platform": {"architecture": "amd64", "os": "linux"}}]}
    i_bytes = json.dumps(inner, separators=(",", ":")).encode()
    i_digest = hashlib.sha256(i_bytes).hexdigest()
    open(os.path.join(blobs, i_digest), "wb").write(i_bytes)
    index = {"schemaVersion": 2, "mediaType": "application/vnd.oci.image.index.v1+json",
             "manifests": [{"mediaType": "application/vnd.oci.image.index.v1+json",
                            "digest": "sha256:" + i_digest, "size": len(i_bytes),
                            "annotations": {"io.containerd.image.name": "docker.io/library/" + tag,
                                            "org.opencontainers.image.ref.name": tag.split(":", 1)[1]}}]}
    open(os.path.join(out, "index.json"), "w").write(json.dumps(index, separators=(",", ":")))
    open(os.path.join(out, "oci-layout"), "w").write('{"imageLayoutVersion":"1.0.0"}')
    legacy = [{"Config": "blobs/sha256/" + cfg_digest, "RepoTags": [tag],
               "Layers": ["blobs/sha256/" + d.split(":", 1)[1] for d in diff_ids]}]
    open(os.path.join(out, "manifest.json"), "w").write(json.dumps(legacy, separators=(",", ":")))
    print("image id (index) sha256:%s  manifest sha256:%s  config sha256:%s  layers %d" % (i_digest, m_digest, cfg_digest, len(diff_ids)))


if __name__ == "__main__":
    main()
