# Notices

Credits and links for every upstream project are in [`CREDITS.md`](CREDITS.md).

This repository's own code and documentation are licensed under Apache-2.0 (see `LICENSE`).

The `pd/` and `rtx/` directories contain code adapted from or used with upstream open-source projects, including Tenstorrent tt-metal, vLLM, FlashInfer, and other libraries. Those components remain under their respective licenses; this repository does not relicense them. The pinned diffs in `rtx/rtxopt/` reference upstream commits in the vLLM project.

Model checkpoints referenced in `docs/model-and-sources.md` are not distributed in this repository. The Nix modules download them from Hugging Face at their pinned revisions. Both are ThinkingCap derivatives under the PolyForm Small Business License 1.0.0 (Qwen base: Apache-2.0); the TT checkpoint is gated. Users must accept and comply with the applicable model licenses.

The `gpu-p2p` module builds NVIDIA's open GPU kernel modules (MIT/GPL-2.0) from a public fork with a P2P patch, pinned by commit and hash. The NVIDIA userspace driver it uses is unfree and comes from nixpkgs.

The benchmark token pool (`bench/`) is built at build time from vLLM sources (Apache-2.0) at a pinned commit; it is not stored in this repository. The decode-matrix tool llm-inference-bench has no license upstream, so it is not redistributed: `bench-localmaxxing` downloads it at run time and checks its sha256.

No prompt logs, user traffic, private benchmark text, or model-derived calibration fixtures are included.
