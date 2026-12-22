# Model and source references

## Model identity

| Side | Artifact | Reference |
| --- | --- | --- |
| Decode (RTX) | W4A16 int4 checkpoint, MTP head | Hugging Face `wasifb/ThinkingCap-Qwen3.8-27B-AutoRound-W4A16`, snapshot `cbbc1a94ae04ac0d4b1a6af0883e33f8c12eb8e4` |
| Prefill (TT) | GPTQ bfp4 (G2) conversion of the FP8 ThinkingCap, MTP head included | Hugging Face `donach/ThinkingCap-Qwen3.8-27B-bfp4-GPTQ-tt` @ `53cb5fef0789a3cf0452553ecab080d76d25df36` (gated; source `bottlecapai/ThinkingCap-Qwen3.8-27B-FP8` @ `e55ba7f6678f02501f5310297d7f5de7c9a243ee`) |
| Public vanilla base / TT-only bundle | Qwen3.8-27B vanilla, GPTQ bfp4-packed, 2×P150a vLLM TT bundle | Hugging Face `donach/qwen3.8-27b-g2-bfp4-packed` @ `79bbd7fdcf04252851bd88cf475ad48bf642d182`; bundle `donach/qwen3.8-27b-p150x2` @ `0b4792ebbc94186aa5bb7e69a581eb9b0b0972aa` |
| Base checkpoint metadata | Qwen3.8-27B (Apache-2.0) | `Qwen/Qwen3.8-27B` @ `37561816e66b5b9153b1b64c10968c18c1e6f4a0`; FP8 `Qwen/Qwen3.8-27B-FP8` @ `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` |

The measured TT+NV configuration was run on the two ThinkingCap checkpoints named above. The vanilla bundle is the public base-model release path; it is listed for license-clean reproduction and is not identical weights to the measured checkpoint. Always use the same model family on TT and RTX and re-gate.

Architecture (both): `Qwen3_5ForConditionalGeneration` / qwen36-family hybrid, 64 layers = 48 Gated DeltaNet + 16 full attention, hidden 5120, 24 attention heads, 4 KV heads, head_dim 256, intermediate 17408, vocab 248320, partial rotary 0.25, MTP hidden layers 1.

## Software sources and pins

| Component | Reference |
| --- | --- |
| TT serving image | `ghcr.io/donach/vllm-tt:k2-mr-pk3r-serve`, config `sha256:0998eb5841e3791d8b55c8be5b8ca80241d25b78753dd7512f75127f25add393`, built from source by [`tt-image/`](../tt-image/). It is the production image `vllm-tt:k2-mr-pk3r` (id `b0332226…`) with its kernel overlay and its 143 read-only serving files baked in as layers |
| TT upstream metal | public fork `https://github.com/dhavli/tt-metal`. The TT image builds from fork commit `3b31bad4ee08f7db85139d83411148e3c7c5222d` (branch `cfx/qwen36-p300-tp2`, on base `v0.79.0-dev20260903`). The release tag `qwen3.8-27b-p150x2-v8` is one commit ahead of it (`7ba4a389`, branch `qwen3.8-27b-p150x2`) and belongs to the vanilla TT-only bundle, not to this image; the serving deltas are in [`tt-image/patches/`](../tt-image/patches/) and [`tt-image/serve/`](../tt-image/serve/files.json) |
| vLLM decode | `packages.vllm-env`: the production lock of 199 wheels ([`nix/pkgs/vllm-env/wheels.json`](../nix/pkgs/vllm-env/wheels.json), also [`rtx/requirements.lock`](../rtx/requirements.lock) for pip); vLLM 0.32.0 on CPython 3.12; public vLLM commit reference `5df63a7203cdb9328d824a27b682e77c7b9928be`; CUDA 13 wheel runtime, torch 2.13+cu130, FlashInfer 0.7.0.post1, NCCL 2.29.7 |
| RTX overlays | `rtx/rtxopt/build-overlay.sh` + `vllm-pr60532-flashinfer.diff` + `vllm-pr57352-on-0.32.diff` (included) |
| Native RTX kernels | built from `rtx/rtxopt/*.cu`, `rtx/rtxopt/fi_ipc_rtx/`, `rtx/rtxopt/marlin_f16acc/` by `packages.rtxopt-native-source` (nvcc 13.4, sm_86); same machine code as the production binaries |
| Open P/D control plane | `pd/router.py`, `pd/adaptive.py`, `pd/costmodel.py`, `pd/policy.py`, `pd/kv_events.py`, `pd/tokenize_hf.py`, `pd/tracker.py`, `pd/ttgate.py`, `pd/ttbreaker.py`, `pd/prompt_guard.py`, `pd/token_log.py`, `pd/live_check.py`, `pd/wire.py`, `pd/sender.py`, `pd/receiver.py`, `pd/ring.py`, `pd/broker.py`, `pd/tt_handoff_connector.py`, `pd/bfp_unpack.py`, `pd/layout.py`, `pd/sources.py`, `pd/state_import.py`, `pd/private_cpu_offload.py` |

Runtime build notes:

- Everything above is built by [`flake.nix`](../flake.nix): `nix build .#vllm-env .#rtxopt .#pd-split .#tt-image`. The NixOS modules use the same packages. See [`deploy.md`](deploy.md).
- Check a pulled or rebuilt TT image with `tt-image/verify-image.py` (config digest and layer diff_ids).

## Checkpoint-dependent assets

- Draft vocabulary ranking: the public-corpus ranking ships (`packages.draft-vocab-public`). Production's RTX ranking was built from traffic and is not included. Build your own with `tt-image/draft-vocab/build_draft_vocab.py`.
- Tokenizer and chat template: from the same checkpoint snapshot as the decode model; verify router `/tokenize` equals decode `/tokenize` for representative messages.
- No prompt logs, user data, calibration data or model-derived private fixtures are part of this repository.

## Third-party notices

This repository is Apache-2.0. Files adapted from vLLM, tt-metal, FlashInfer or other upstream projects retain their upstream licenses and notices. When redistributing an image or combined work, include the license texts of all shipped components and comply with their terms.
