# TT serving image: build from source

This directory builds the Tenstorrent prefill image that the published configuration runs, from pinned public sources. A prebuilt copy is on GHCR:

```bash
docker pull ghcr.io/donach/vllm-tt:k2-mr-pk3r-serve
```

You do not need to build it yourself. Build it when you want to check the image, or to change the code in it.

## What is in the image

| Layers | Content | Source |
| --- | --- | --- |
| 1–16 | Tenstorrent TT-Metalium release base, Ubuntu 22.04 | `ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64:v0.79.0-dev20260903`, pinned by digest in `nix/image/base-layers-runtime.json` |
| 17 `venv` | Python venv with vLLM and the `ttnn` wheel, compiled here | tt-metal fork `github.com/dhavli/tt-metal` @ `3b31bad4`, the patches in `patches/`, Python wheels pinned in `nix/image/venv-lock.json` |
| 18 `metal` | `/opt/tt-metal-src`: the patched tt-metal tree | same as above |
| 19 `plugin` | `/opt/vllm-tt-plugin`: the vLLM Tenstorrent plugin | pinned in `images/pk3r-b0332226/sources.lock.json` |
| 20 `extras` | patch files, `uv`, `patchelf` | pinned |
| 21 `overlay` | 48 kernel and library files rebuilt with the 12 performance patches in `bench/overlays/*.json` | `patches/tt-metal/` |
| 22 `serve` | 143 serving files: Qwen model code, plugin files, probe kernels, the MTP draft-vocab ranking | `serve/files.json` |

Layers 1–21 are the same as the production image (`vllm-tt:k2-mr-pk3r` plus its overlay): a clean build gives OCI index `sha256:73e4bca4…390a` for them, the same id as the production build. Layer 22 holds the files that production mounts read-only into the container. With layer 22 in the image, you do not need those mounts. You still mount the devices, hugepages, model weights and caches, as in [`docs/configuration.md`](../docs/configuration.md).

## Build

You need Linux x86_64 with Nix, about 120 GB of free disk and 16 GB of RAM or more.

```bash
cd tt-image
nix build -f nix/image/image.nix image-serve -L -o result-serve
python3 -I verify-image.py result-serve        # must print PASS
tar -C result-serve -c . | docker load
```

The first build downloads about 6 GB and compiles tt-metal. Our clean-room build on a 14-core VM with an empty Nix store and a slow internet link took under 2 hours. Nix caches every step, so a second build is fast.

Every input is pinned: the base layers by digest, git sources by commit and tree hash, patches and files by sha256. If a download changes, the build stops with a hash error. It does not build a different image.

## Check the image

`verify-image.py` compares the config digest and the 22 layer diff_ids with `pins.json`. A registry compresses layers, but these values do not change. So you can also check a pulled image:

```bash
docker image inspect ghcr.io/donach/vllm-tt:k2-mr-pk3r-serve --format '{{.Id}} {{json .RootFS.Layers}}'
```

## Publish

The shared publish workflow builds this image, runs `verify-image.py` and pushes the image to GHCR (target `qwen3.8-27b-tt`). It runs on a `publish/qwen3.8-27b-tt/<label>` tag or by hand. See [`publish/README.md`](../publish/README.md).

## Licenses

tt-metal and the vLLM plugin are Apache-2.0 (Tenstorrent). vLLM is Apache-2.0. The patches in `patches/` change those projects and have the same license. The base image includes Ubuntu packages under their own licenses.

## MTP draft vocabulary

The TT side drafts tokens with a reduced vocabulary of the 65,536 most frequent tokens. The ranking file is in the image (layer 22, `draft_vocab/thinkingcap-freq-rank.npy`). It was built from public corpora only (SlimPajama-6B, UltraChat 200k, OpenR1-Math), not from user traffic. To rebuild it for another checkpoint or tokenizer, use [`draft-vocab/build_draft_vocab.py`](draft-vocab/build_draft_vocab.py). The script header gives the corpus and the command.
