#!/usr/bin/env python3
"""Check a built OCI image layout against pins.json.

  python3 -I verify-image.py <oci-layout-dir> [pins.json]

Compares the config digest and every layer diff_id (the sha256 of the uncompressed layer)
with the published pins. These two values do not change when a registry compresses the
layers, so `docker image inspect` of a pulled image shows the same config and diff_ids.
"""
import json
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
out = sys.argv[1]
pins = json.load(open(sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "pins.json")))


def blob(digest):
    algo, hexd = digest.split(":", 1)
    return json.load(open(os.path.join(out, "blobs", algo, hexd)))


index = json.load(open(os.path.join(out, "index.json")))
inner_digest = index["manifests"][0]["digest"]
inner = blob(inner_digest)
manifest = blob(inner["manifests"][0]["digest"]) if "manifests" in inner else inner
config_digest = manifest["config"]["digest"]
diff_ids = blob(config_digest)["rootfs"]["diff_ids"]

print("image id (OCI index):", inner_digest)
print("config:", config_digest)
print("layers:", len(diff_ids))

bad = []
if config_digest != pins["config"]:
    bad.append(f"config {config_digest} != pinned {pins['config']}")
if diff_ids != pins["diff_ids"]:
    for i, (a, b) in enumerate(zip(diff_ids, pins["diff_ids"])):
        if a != b:
            bad.append(f"layer {i}: {a} != pinned {b}")
    if len(diff_ids) != len(pins["diff_ids"]):
        bad.append(f"{len(diff_ids)} layers, pinned {len(pins['diff_ids'])}")
if bad:
    print("FAIL")
    print("\n".join(bad))
    sys.exit(1)
print("PASS: config and all layer diff_ids equal the pins")
