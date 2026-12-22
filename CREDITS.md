# Credits and prior art

This stack was built on open work by others. This page lists every public project we used, adapted, benchmarked against or learned from. Licenses and redistribution terms are in [`NOTICE.md`](NOTICE.md). Third-party figures that these projects publish are theirs, and we have not reproduced them unless a record in [`benchmarks/`](benchmarks/) says so.

## Tenstorrent side

| Project | What we used or learned |
| --- | --- |
| [tenstorrent/tt-metal](https://github.com/tenstorrent/tt-metal) | The TT-Metalium / TTNN stack the prefill server runs on. We backport PRs [#55922](https://github.com/tenstorrent/tt-metal/pull/55922), [#58922](https://github.com/tenstorrent/tt-metal/pull/58922) and [#59325](https://github.com/tenstorrent/tt-metal/pull/59325), and carry PR [#53587](https://github.com/tenstorrent/tt-metal/pull/53587) (the fused GDN decode op) and PR [#53320](https://github.com/tenstorrent/tt-metal/pull/53320) (the TP2/P300 prefill deadlock fix) ([`tt-image/patches/`](tt-image/patches/)). PR [#55548](https://github.com/tenstorrent/tt-metal/pull/55548) (MTP self-speculative decoding for this model family) was our reference for MTP. PR [#60161](https://github.com/tenstorrent/tt-metal/pull/60161) (fused decode boundary) was measured and not shipped |
| [dhavli/tt-metal](https://github.com/dhavli/tt-metal) | The public tt-metal fork that the TT image builds on (tag `qwen3.8-27b-p150x2-v8`) |
| [Thatch-cloud/Tenstorrent.Blackhole-Qwen3.8-27B](https://github.com/Thatch-cloud/Tenstorrent.Blackhole-Qwen3.8-27B) | The first public Qwen3.8-27B on 2× P150a, TP=2. Source of the fused GDN ops in our image, and an optimisation log that we re-measured lever by lever |
| [tenstorrent/vllm](https://github.com/tenstorrent/vllm), [tenstorrent/vllm-tt-plugin](https://github.com/tenstorrent/vllm-tt-plugin) | The vLLM fork and platform plugin that serve the TT side |
| [tenstorrent/tt-llk](https://github.com/tenstorrent/tt-llk), [tenstorrent/tt-sw-manifest](https://github.com/tenstorrent/tt-sw-manifest) | Low-level kernels and the release manifest the image pins against |
| [tenstorrent/tt-isa-documentation](https://github.com/tenstorrent/tt-isa-documentation) | Blackhole architecture reference for the kernel work |
| [tenstorrent/tt-cli](https://github.com/tenstorrent/tt-cli), tt-model ([tenstorrent/tt-model-manager](https://github.com/tenstorrent/tt-model-manager)), [tt-inference-server](https://github.com/tenstorrent/tt-inference-server), [tt-smi](https://github.com/tenstorrent/tt-smi), [tt-flash](https://github.com/tenstorrent/tt-flash), [tt-kmd](https://github.com/tenstorrent/tt-kmd) | Tenstorrent's own tools. The bundle is built for `tt serve` ([`.claude/skills/`](.claude/skills/)), and the host modules use tt-kmd, tt-smi and tt-flash |
| [tt-hous/ornith-1.0-35b-p150](https://huggingface.co/tt-hous/ornith-1.0-35b-p150) | A single-P150 model with TTNN decode optimisations. We read its source for op-count and grid ideas |
| [zoecarver/tt-lang-models](https://github.com/zoecarver/tt-lang-models) | TT-Lang research models. Our reference for hand-written fused kernels |
| [mando2222/qwen3.8-27b-dflash2-vision-p300x2-q4kv-v6-thin-cp4](https://huggingface.co/mando2222/qwen3.8-27b-dflash2-vision-p300x2-q4kv-v6-thin-cp4) | A published Qwen3.8-27B P300x2 bundle whose decode kernels we audited and ported in experiments |
| [whitehole](https://pypi.org/project/whitehole/) | Third-party Tenstorrent runtime. We kept one idea, its ceil-based block exponent, and never ran it |

## NVIDIA side

| Project | What we used or learned |
| --- | --- |
| [vllm-project/vllm](https://github.com/vllm-project/vllm) | The decode server (vLLM 0.32). We apply PR [#60532](https://github.com/vllm-project/vllm/pull/60532) (FlashInfer decode for speculative-verify queries below SM90) and PR [#57352](https://github.com/vllm-project/vllm/pull/57352) (plan from CPU sequence-length bounds) ([`rtx/rtxopt/`](rtx/rtxopt/)) |
| [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) | Attention kernels and the PCIe IPC all-reduce on the RTX cards |
| [IST-DASLab/marlin](https://github.com/IST-DASLab/marlin) | The int4 GEMM that our fp16-accumulate kernel is adapted from ([`rtx/rtxopt/marlin_f16acc/`](rtx/rtxopt/marlin_f16acc/)). Comments there also cite NVIDIA FasterTransformer and jax-ml/ml_dtypes |
| [noon-at-cgn/geforce-dynbar1-p2p](https://github.com/noon-at-cgn/geforce-dynbar1-p2p), [noon-at-cgn/geforce-bar1-resize](https://github.com/noon-at-cgn/geforce-bar1-resize) | The patched open NVIDIA kernel modules that enable P2P on GeForce cards, and the BAR1 resize tool ([`nix/modules/gpu-p2p.nix`](nix/modules/gpu-p2p.nix)) |

## Models and quantization

| Project | What we used or learned |
| --- | --- |
| [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | The base model |
| [bottlecapai/ThinkingCap-Qwen3.8-27B-FP8](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-27B-FP8) | The fine-tune we serve and measure; source of the TT checkpoint |
| [wasifb/ThinkingCap-Qwen3.8-27B-AutoRound-W4A16](https://huggingface.co/wasifb/ThinkingCap-Qwen3.8-27B-AutoRound-W4A16) | The RTX decode checkpoint (int4 on every linear, MTP head included) |
| [intel/auto-round](https://github.com/intel/auto-round) | The quantization method behind that checkpoint |
| [RedHatAI/Qwen3.8-27B-INT4](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4), [unsloth/Qwen3.8-27B-NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4), [QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4) | Quantized checkpoints we compared. Their layer coverage told us which groups tolerate 4-bit. unsloth NVFP4 is the checkpoint we ran on the rented RTX 5090 and DGX Spark |
| [RadixArk/Qwen3.8-27B-DSpark](https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark), [sgl-project/SpecForge](https://github.com/sgl-project/SpecForge), [arXiv 2607.05147](https://arxiv.org/abs/2607.05147) | The DSpark drafter. An algorithm reference for speculative decoding |
| [PixelML/Qwen3.8-27B-KVA-Projector](https://huggingface.co/PixelML/Qwen3.8-27B-KVA-Projector) | A prefill-acceleration approach we evaluated. We chose prefix caching instead |

## Benchmarks and build

| Project | What we used or learned |
| --- | --- |
| [local-inference-lab/llm-inference-bench](https://github.com/local-inference-lab/llm-inference-bench) | The decode matrix (v0.7.7). Downloaded at run time, not redistributed |
| [0xBakeer/Qwen3.8-27B-FP8-on-a-single-DGX-Spark](https://github.com/0xBakeer/Qwen3.8-27B-FP8-on-a-single-DGX-Spark) | Depth-versus-concurrency observations on a DGX Spark |
| [NixOS/nixpkgs](https://github.com/NixOS/nixpkgs) | Every package, image and host module here is a pinned Nix build |
