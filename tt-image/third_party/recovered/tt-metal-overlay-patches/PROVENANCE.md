# Recovered: tt-metal patches 0009 and 0010

Two of the three overlay patches that `vllm-tt:leverA4` applied to `/opt/tt-metal-src`
(`docker/Dockerfile.vllm-tt-overlay`, deleted in `93c9f734`; its text is in `93c9f734^`).
They were deleted from `patches/tt-metal/` in the same commit as dead, so they are no longer
in the tree, but the image still serves a `model_config.py` / `weight_mapping.py` that carry them.

| File | Recovered from | sha256 |
|---|---|---|
| `0009-qwen36-nvfp4-compressed-tensors-loader.patch` | `git show 93c9f734^:patches/tt-metal/0009-qwen36-nvfp4-compressed-tensors-loader.patch` (added in `629f91cb`) | `c8a41068e5b01b8f612cf8c994267304d484dc1595510794c617de84bd3d2425` |
| `0010-qwen36-single-device-lazy-state-dict.patch` | `git show 93c9f734^:patches/tt-metal/0010-qwen36-single-device-lazy-state-dict.patch` (added in `8b631f44`) | `8c0c9537ac1862e026be122d30d71e10dfdd8e4bc50f2357716a9effda0f83c0` |

Both sha256 values equal the manifest rows of the copies the image keeps at
`/opt/tt-stack-patches-overlay/0009-*.patch` and `0010-*.patch`
(`images/pk3r-b0332226/manifest.tsv.zst`), so these are the exact bytes the image applied.
The bytes come from git history, not from the image archive.

Used by `tools/image-archive/stage-tree.py` through `images/pk3r-b0332226/sources.lock.json`.
