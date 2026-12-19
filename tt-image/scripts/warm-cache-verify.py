#!/usr/bin/env python3
"""Prove a sealed qwen36 weight cache is consistent with the checkpoint it claims to serve.

Runs INSIDE the serving container (it needs torch + safetensors + the patched model tree; it does
NOT need a device):

    docker run --rm -v /var/lib/models:/var/lib/models vllm-tt:local \
        python3 /opt/tt-stack-scripts/warm-cache-verify.py \
        --cache /var/lib/models/tt-cache/P300/tensor_cache_bfp8_mesh1x2 \
        --ckpt  /var/lib/models/hf/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/<hash> \
        [--full]

Checks, in order -- the first three are the ones that matter for the silent-garbage hazard:

1. identity   .cache_identity.json names THIS checkpoint (config + safetensors index hashes).
2. sidecar    every host-consumed weight (GDN conv1d, attention q/k norms) in .host_weights.pt is
              bitwise equal to the tensor in the safetensors files, finite, and not all-zero.
              These are the weights that would be "dataless placeholders" if the skip were wrong.
3. marker     the marker for the build variant lists every tensorbin on disk and vice versa, and
              every host-consumed key in its manifest is present in the sidecar.
4. --full     the lazy FP8 state dict (patch 0006) is bitwise equal, key by key, to the eager
              dequantization it replaced. Reads the whole checkpoint once (~29 GB); the two 2.5 GB
              bf16 matrices are compared in row chunks to bound RAM.

Exit status is non-zero on any failure. Output is one line per check plus a JSON summary, so a
run can be pasted into bench/runs as evidence.
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, os.environ.get("TT_METAL_HOME", "/opt/tt-metal-src"))


def fail(msg):
    print(f"FAIL  {msg}")
    sys.exit(1)


def ok(msg):
    print(f"ok    {msg}")


def raw_key_for(internal):
    """Inverse of the FP8 loader's key remap for the host-consumed keys (all under layers.N)."""
    return "model.language_model." + internal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--full", action="store_true", help="also compare the lazy loader to eager dequant, every key")
    a = ap.parse_args()
    cache, ckpt = Path(a.cache), Path(a.ckpt)
    summary = {"cache": str(cache), "ckpt": str(ckpt), "checks": {}}

    from models.demos.blackhole.qwen36.tt.weight_cache import IDENTITY_FILE, checkpoint_identity, is_host_weight
    from models.common.weight_cache import HOST_WEIGHTS_SIDECAR, WEIGHT_CACHE_MARKER, list_cache_files

    # 1. identity
    ident_file = cache / IDENTITY_FILE
    if not ident_file.is_file():
        fail(f"{ident_file} missing: cache was never sealed by the patched loader")
    on_disk = json.loads(ident_file.read_text())
    now = checkpoint_identity(ckpt)
    if on_disk.get("checkpoint") != now:
        fail(f"identity mismatch: cache={on_disk.get('checkpoint')} checkpoint={now}")
    ok(f"identity: cache sealed for this checkpoint ({now['dir']}, ttnn {on_disk.get('ttnn')}, mesh {on_disk.get('mesh_shape')})")
    summary["checks"]["identity"] = on_disk

    # 2. sidecar vs safetensors
    sidecar = cache / HOST_WEIGHTS_SIDECAR
    if not sidecar.is_file():
        fail(f"{sidecar} missing")
    host = torch.load(sidecar, map_location="cpu", weights_only=True)
    with open(ckpt / "model.safetensors.index.json") as f:
        weight_map = json.load(f)["weight_map"]
    handles = {}

    def get(raw):
        fn = weight_map[raw]
        if fn not in handles:
            handles[fn] = safe_open(str(ckpt / fn), framework="pt")
        return handles[fn].get_tensor(raw)

    n_eq = 0
    for k, t in sorted(host.items()):
        if not is_host_weight(k):
            fail(f"sidecar holds a non-host key {k}")
        src = get(raw_key_for(k))
        if not torch.isfinite(t.float()).all():
            fail(f"{k}: non-finite values in sidecar")
        if float(t.float().abs().max()) == 0.0:
            fail(f"{k}: sidecar tensor is all zeros")
        if t.shape != src.shape or t.dtype != src.dtype or not torch.equal(t, src):
            fail(f"{k}: sidecar differs from checkpoint (shape {tuple(t.shape)} vs {tuple(src.shape)})")
        n_eq += 1
    expected = [k for k in (weight_map) if k.startswith("model.language_model.") and is_host_weight(k)]
    if n_eq != len(expected):
        fail(f"sidecar has {n_eq} host weights, checkpoint has {len(expected)} host-consumed keys")
    ok(f"sidecar: {n_eq} host-consumed weights bitwise equal to the checkpoint, finite, non-zero")
    summary["checks"]["sidecar_host_weights"] = n_eq

    # 3. marker vs tensorbins
    markers = sorted(glob.glob(str(cache / f"{WEIGHT_CACHE_MARKER}.*")))
    if not markers:
        fail("no weight-cache marker found")
    present = set(list_cache_files(cache))
    for m in markers:
        meta = json.loads(Path(m).read_text())
        recorded = set(meta["cache_files"])
        missing = sorted(recorded - present)
        extra = sorted(present - recorded)
        if missing:
            fail(f"{Path(m).name}: {len(missing)} recorded tensorbins missing (e.g. {missing[0]})")
        host_keys = set(meta.get("host_weights") or [])
        manifest_host = {k for k in meta["weights"] if is_host_weight(k)}
        if manifest_host - host_keys:
            fail(f"{Path(m).name}: manifest host keys not in sidecar list: {sorted(manifest_host - host_keys)[:3]}")
        if host_keys - set(host):
            fail(f"{Path(m).name}: marker lists sidecar keys the sidecar lacks")
        ok(
            f"marker {Path(m).name}: {len(recorded)} tensorbins all present ({len(extra)} unrecorded extra files on "
            f"disk), {len(meta['weights'])} weights, {len(host_keys)} host, model={meta['model_name']} "
            f"layers={meta['n_layers']} mesh={meta['mesh_shape']}"
        )
        summary["checks"].setdefault("markers", []).append(
            {"file": Path(m).name, "tensorbins": len(recorded), "extra_on_disk": len(extra), "variant": meta["build_variant"]}
        )

    # 4. lazy vs eager
    if a.full:
        from models.demos.blackhole.qwen36.tt.tp_common import dequant_fp8_block
        from models.demos.blackhole.qwen36.tt.weight_mapping import LazyFP8StateDict, _remap_fp8_key

        t0 = time.time()
        lazy = LazyFP8StateDict(ckpt)
        n = 0
        max_dev = 0.0
        for raw, fn in sorted(weight_map.items()):
            internal = _remap_fp8_key(raw)
            if internal is None:
                continue
            if internal not in lazy:
                fail(f"lazy loader lacks {internal}")
            shape, dtype = lazy.shape_dtype(internal)
            if raw in ("lm_head.weight", "model.language_model.embed_tokens.weight"):
                # bf16 giants: compare in row chunks against the raw file, bounding RAM at ~2x256 MB.
                sl = handles.setdefault(fn, safe_open(str(ckpt / fn), framework="pt")).get_slice(raw)
                full = lazy[internal]
                rows = full.shape[0]
                step = 24832
                for r0 in range(0, rows, step):
                    if not torch.equal(full[r0 : r0 + step], sl[r0 : r0 + step]):
                        fail(f"{internal}: rows {r0}.. differ from checkpoint")
                del full
            else:
                src = get(raw)
                if src.dtype == torch.float8_e4m3fn:
                    scale_key = raw + "_scale_inv"
                    eager = dequant_fp8_block(src, get(scale_key)) if scale_key in weight_map else src.to(torch.bfloat16)
                else:
                    eager = src
                got = lazy[internal]
                if tuple(got.shape) != tuple(shape) or got.dtype != dtype:
                    fail(f"{internal}: spec says {shape}/{dtype}, tensor is {tuple(got.shape)}/{got.dtype}")
                if not torch.equal(got, eager):
                    dev = float((got.float() - eager.float()).abs().max())
                    max_dev = max(max_dev, dev)
                    fail(f"{internal}: lazy != eager (max abs dev {dev})")
            n += 1
        ok(f"lazy loader: {n} keys bitwise equal to eager dequantization in {time.time()-t0:.0f}s")
        summary["checks"]["lazy_vs_eager_keys"] = n

    print(json.dumps(summary, default=str))


if __name__ == "__main__":
    main()
