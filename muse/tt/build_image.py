#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Add the curated Muse runtime and offline launcher to the pinned TT OCI base."""

import argparse
import calendar
import hashlib
import json
from pathlib import Path
import sys
import time


INSTALL = "/opt/muse"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--oci-helpers", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.oci_helpers))
    from mkbundle import read_layout, tar_layer, write_json

    manifest, config, base_digest = read_layout(str(args.base))
    release = json.loads((args.source / "release.json").read_text())
    blobs = args.out / "blobs/sha256"
    blobs.mkdir(parents=True)
    # Different layer positions can reference the same content-addressed blob.
    for digest in dict.fromkeys(desc["digest"] for desc in manifest["layers"]):
        name = digest.split(":", 1)[1]
        (blobs / name).symlink_to((args.base / "blobs/sha256" / name).resolve())

    files = {f"{INSTALL}/{p.relative_to(args.source).as_posix()}": p.read_bytes()
             for p in (list((args.source / "src/muse_tp2").glob("*.py"))
                       + [args.source / "entrypoint.py", args.source / "release.json"])}
    dirs = {f"{INSTALL}{suffix}": 0o755 for suffix in ("", "/src", "/src/muse_tp2")}
    epoch = calendar.timegm(time.strptime(config["created"][:19], "%Y-%m-%dT%H:%M:%S"))
    digest, size = tar_layer(str(blobs), files, dirs, epoch)
    layer = {"mediaType": "application/vnd.oci.image.layer.v1.tar",
             "digest": "sha256:" + digest, "size": size}

    runtime = config.setdefault("config", {})
    runtime["Entrypoint"] = ["/opt/venv/bin/python3", INSTALL + "/entrypoint.py"]
    runtime["Cmd"] = ["--help"]
    runtime.setdefault("Labels", {}).update({
        "org.opencontainers.image.title": release["name"],
        "io.tt-stack-pub.base-image": base_digest,
    })
    config["rootfs"]["diff_ids"].append(layer["digest"])
    config.setdefault("history", []).append({"created": config["created"], "created_by": "nix: Muse TT runtime"})

    def blob(obj, media_type):
        data = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode()
        digest = hashlib.sha256(data).hexdigest()
        (blobs / digest).write_bytes(data)
        return {"mediaType": media_type, "digest": "sha256:" + digest, "size": len(data)}

    config_desc = blob(config, "application/vnd.oci.image.config.v1+json")
    manifest = {"schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
                "config": config_desc, "layers": manifest["layers"] + [layer]}
    manifest_desc = blob(manifest, "application/vnd.oci.image.manifest.v1+json")
    config_hash = config_desc["digest"].split(":", 1)[1]
    tag = f"tt-model/{release['name']}:{config_hash[:12]}"
    manifest_desc["annotations"] = {"io.containerd.image.name": f"docker.io/{tag}",
                                    "org.opencontainers.image.ref.name": config_hash[:12]}
    write_json(str(args.out / "index.json"), {"schemaVersion": 2, "manifests": [manifest_desc]}, compact=True)
    write_json(str(args.out / "oci-layout"), {"imageLayoutVersion": "1.0.0"}, compact=True)
    write_json(str(args.out / "manifest.json"), [{
        "Config": "blobs/sha256/" + config_hash, "RepoTags": [tag],
        "Layers": ["blobs/sha256/" + d.split(":", 1)[1] for d in config["rootfs"]["diff_ids"]]
    }], compact=True)


if __name__ == "__main__":
    main()
