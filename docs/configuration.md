# Configuration reference

This is the **single published configuration**. To install it, follow [`deploy.md`](deploy.md). Exact machine-readable copies are in [`configs/`](../configs/). Placeholders (`${TT_HOST}`, `${DECODE_HOST}`, `${MODEL_DIR}`, `${PD_ROOT}`, ...) are operator-supplied; nothing here depends on a lab hostname.

## Machine-readable files

| File | What it is |
| --- | --- |
| [`configs/manifest.json`](../configs/manifest.json) | Checkpoint/source/image identities and hardware summary |
| [`configs/tt-serving.env`](../configs/tt-serving.env) | TT serving environment variables (placeholders for local paths and targets) |
| [`configs/tt-serving.args.json`](../configs/tt-serving.args.json) | TT vLLM server arguments |
| [`configs/rtx-decode.env`](../configs/rtx-decode.env) | RTX decode environment variables |
| [`configs/rtx-decode.args.json`](../configs/rtx-decode.args.json) | RTX vLLM decode arguments as the unit passes them (placeholders filled in). `--kv-cache-dtype` and `--attention-backend` appear twice; the later `int4_per_token_head` / `TRITON_ATTN` win (argparse, last wins) |
| [`configs/kv-transfer-config.json`](../configs/kv-transfer-config.json) | MultiConnector JSON with TTHandoffConnector + PrivateCPUOffloadingSpec |
| [`configs/router.env`](../configs/router.env) | Router environment; policy arguments are in [`configs/router.args.json`](../configs/router.args.json), rendered by the launcher |
| [`configs/broker.env`](../configs/broker.env) | Broker arena/port/name overrides |
| [`configs/tt-bundle.yaml`](../configs/tt-bundle.yaml) | Public vanilla TT-only bundle reference for a licensed base-model reproduction |

## Hardware

### Prefill host (TT)

- 2× Tenstorrent Blackhole P150a, 32 GB GDDR6 each, dual-slot active cooling.
- One QSFP-DD cable between the cards; `P300` descriptor / `(1,2)` mesh; 2 Ethernet links train. `FABRIC_1D`.
- PCIe can be Gen2 ×16 on a host with BIOS limits; this is acceptable for prefill/export (weights stay in device DRAM; host dispatch matters most for TT decode).
- Host RAM ≥ 94 GiB recommended; production uses a 76 GiB container limit (52 GiB host KV tier + prefix snapshots + engine). 2× 1 GiB hugepages per card.
- Container devices: `/dev/tenstorrent/0`, `/dev/tenstorrent/1`.

### Decode host (RTX)

- 4× NVIDIA GeForce RTX 3080 10 GB, TP=4; driver/CUDA runtime pinned by the environment lock.
- Host RAM ≥ 188 GiB recommended; 32 GiB pinned CPU KV offload + 24 GiB broker arena coexist with the decode engine and OS.
- Fast direct link to the TT host (40 GbE point-to-point measured at ~2.8 GB/s application-level; 10 GbE is the minimum the workload tolerates, 1 GbE is too slow).
- GPU P2P comes from a patched open NVIDIA driver (615.71.09, [`noon-at-cgn/geforce-dynbar1-p2p`](https://github.com/noon-at-cgn/geforce-dynbar1-p2p)) with a 16 GiB BAR1 per card and power limits of 160–180 W. The stock GeForce driver has no P2P. Module: [`nix/modules/gpu-p2p.nix`](../nix/modules/gpu-p2p.nix). Collectives use FlashInfer PCIe-IPC all-reduce and NCCL `NCCL_P2P_LEVEL=SYS`.

## Models and sources

See [`configs/manifest.json`](../configs/manifest.json) and [`docs/model-and-sources.md`](model-and-sources.md). In short:

- Architecture: Qwen3.8-27B (hybrid: 64 layers = 48 Gated DeltaNet + 16 full attention, 24 attention heads, 4 KV heads, head_dim 256, hidden 5120, vocab 248320, MTP head present).
- Measured checkpoint: `wasifb/ThinkingCap-Qwen3.8-27B-AutoRound-W4A16` revision `cbbc1a94ae04ac0d4b1a6af0883e33f8c12eb8e4` for RTX W4A16 int4.
- TT checkpoint: `donach/ThinkingCap-Qwen3.8-27B-bfp4-GPTQ-tt` @ `53cb5fef0789a3cf0452553ecab080d76d25df36`, a GPTQ bfp4 (G2) conversion of `bottlecapai/ThinkingCap-Qwen3.8-27B-FP8` @ `e55ba7f6`, served with `--model $MODEL_DIR`. It is a different quantization of the same model from the RTX checkpoint. Its MTP head (`mtp.*`) is byte-identical to the FP8 source, so `MTP_WEIGHTS_DIR` is the same directory as `MODEL_DIR`.
- Public vanilla base bundle: `donach/qwen3.8-27b-p150x2` revision `0b4792ebbc94186aa5bb7e69a581eb9b0b0972aa` (TT-only, vanilla Qwen3.8-27B). If you use the vanilla bundle, use a matching vanilla RTX quant; **do not mix checkpoints between TT and RTX**.

## TT serving (prefill + export)

- Image: `ghcr.io/donach/vllm-tt:k2-mr-pk3r-serve` (config `sha256:0998eb5841e3791d8b55c8be5b8ca80241d25b78753dd7512f75127f25add393`). Build it yourself with [`tt-image/`](../tt-image/README.md). Production runs the same content as `vllm-tt:k2-mr-pk3r` (id `b0332226…`) plus file mounts; this image has those files baked in. Layers 1–21 are unchanged from the previous arm; layer 22 (the serving files) changed for `-pfd`. The registry tag was checked on 2026-12-22: its config and all 22 layer diff IDs equal [`tt-image/pins.json`](../tt-image/pins.json). If a later arm change is not pushed yet, the tag can hold an older image, and the layer check of `tt-prefill-image.service` refuses it (see [`limitations.md`](limitations.md)).
- Arm: `ship-cdr8g-vision-pd-pfd` (prefill production arm + P/D state exporter + MTP KV + visual N-1 export, plus the faster prefill kernels below). It replaced `ship-cdr8g-vision-pd` on 2026-12-21. The two arms differ only in environment; the serving files are the same.
- Platform: card firmware bundle 19.17.2, `tt-kmd` 2.13.0 (`nix/modules/tt-host.nix`), `tt-smi` 6.8.2 (`nix/tt/tt-smi.nix`).
- Container memory: 76 GiB; server name `qwen3.8-27b-tt`; port 8000.
- Server args (see [`tt-serving.args.json`](../configs/tt-serving.args.json)):
  - `--max_num_seqs 8`, `--max_model_len 262144`, `--block_size 2048`
  - `--max-num-batched-tokens 262144`, `--mm-processor-cache-gb 0`
  - `--shutdown-timeout 45`: on SIGTERM, vLLM lets running requests finish for up to 45 s
  - `--enable-prefix-caching --mamba-cache-mode align --mamba-ssm-cache-dtype bfloat16`
  - `--override-generation-config {"min_p":0.0,"temperature":1.0,"top_k":20,"top_p":0.95}`
  - `--kv-transfer-config TTHostTierConnector` with `host_gib=52`, `offload_prompt_only=true`, `eviction_policy=lru`
  - `--additional-config {"tt":{"fabric_config":"FABRIC_1D","l1_small_size":24576,"sample_on_device_mode":"decode_only","trace_region_size":1342177280}}`
  - `--reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml`
  - `--limit-mm-per-prompt {"image":{"count":1,"width":640,"height":640},"video":{"count":1,"num_frames":8,"width":640,"height":640}}`
- Environment highlights (full list in [`tt-serving.env`](../configs/tt-serving.env)):
  - `MESH_DEVICE=P300`, `VLLM_PLUGINS=tt,tt_model_registry`
  - TT prefix/cache: `QWEN36_PREFIX_CACHING=1`, `QWEN36_KV_HOST_TIER=1`, `QWEN36_KV_HOST_TIER_GIB=52`, `QWEN36_MAX_TOKENS_ALL_USERS=750000`, `QWEN36_GDN_ID_POOL=512`, `QWEN36_PREFIX_MAX_SNAPSHOTS` (`auto` in production; the Nix module and bundle fill it), snapshot/one-step/defer levers from `ship-cdr8g-vision-pd`.
  - SSD prefix persistence: `QWEN36_KV_HOST_TIER_DISK_DIR=${TT_CACHE_DIR}/host-tier`, `QWEN36_KV_HOST_TIER_DISK_GIB=8`, `QWEN36_KV_HOST_TIER_DISK_SAVE_S=30`. The host tier writes its hottest prefix entries to disk every 30 s (at most 8 GiB) and loads them at boot, so a restart keeps warm prefixes.
  - Prefill kernels added by `-pfd`: `QWEN36_GDN_TURBO=1` (fused Gated DeltaNet prefill, with `_QKV_BF8`, `_OUT_BF8`, `_PREP_FID=hifi2`), `QWEN36_PREFILL_ATTN_GATE_FUSE=1` with `QWEN36_PREFILL_ATTN_GATE_BF8=1`, `QWEN36_PREFILL_QK_NORM_ROPE_FUSE=1`, `QWEN36_SDPA_QPAIR=1` with `TT_SDPA_GQA_MCAST_QPAIR=1`, `QWEN36_PREFILL_ROPE_HOST_CACHE=1` (RoPE tables cached on the host), `QWEN36_PREFILL_SYNC_EVERY=32`. Each fused kernel runs a self-test against the unfused path at boot and prints a banner; the boot check requires those banners.
  - P/D exporter: `QWEN36_PD_EXPORT=1`, `QWEN36_PD_EXPORT_MTP=1`, bounded `QWEN36_PD_EXPORT_MAX_QUEUED_MB=12288` (the queue of exports not yet sent, across all live sessions), target allowlist `QWEN36_PD_EXPORT_TARGET_ALLOW=${DECODE_HOST}:18731`, visual export `QWEN36_PD_VISUAL_EXPORT=1`.
  - Do not change the allowlist to a wildcard. The router supplies the per-request target; only the decode broker address belongs on the allowlist.
- Boot check: every banner in [`nix/tt/expected-banners.json`](../nix/tt/expected-banners.json) (the banners of `ship-cdr8g-vision-pd-pfd`) is present in the current boot; `QWEN36_PD_EXPORT engaged: wire format v1`, host-tier and KV-dtype self-tests exact; `/health` 200; real completion on `:8000`.

## RTX decode

- vLLM 0.32.0 on CPython 3.12, torch 2.13+cu130, FlashInfer 0.7.0.post1, NCCL 2.29.7, CUDA 13 wheels; overlays generated from pinned vLLM sources and the two patches in [`rtx/rtxopt/`](../rtx/rtxopt/) (`build-overlay.sh`).
- Args: see [`rtx-decode.args.json`](../configs/rtx-decode.args.json). Effective values:
  - `--tensor-parallel-size 4`, port 8765, served names `pdrtx` and `thinkingcap-qwen3.8-27b-rtx`
  - `--max-model-len 262144`, `--max-num-seqs 16`, `--max-num-batched-tokens 2048`, `--gpu-memory-utilization 0.845`
  - `--enable-prefix-caching --mamba-ssm-cache-dtype bfloat16`
  - `--kv-events-config` publishes vLLM KV cache events on `tcp://*:5557` (ZMQ PUB) for the router's real prefix-cache index. vLLM 0.32 binds only a wildcard (`*`), `::` or `ipc://`/`inproc://` endpoint; `tcp://127.0.0.1:5557` would make it *connect*. So the socket listens on every interface, and each `BlockStored` event carries the **token IDs** of the cached block. Keep port 5557 reachable from the decode host only (the NixOS modules open only the router and broker ports; with scripts, add your own firewall rule). See [`limitations.md`](limitations.md)
  - `--speculative-config {"method":"mtp","num_speculative_tokens":3,"use_local_argmax_reduction":true,"draft_sample_method":"probabilistic"}`
  - `--kv-cache-dtype int4_per_token_head --attention-backend TRITON_ATTN` (last-wins over the earlier `fp8`/`FLASHINFER` defaults)
  - `-cc {"max_cudagraph_capture_size":64}`
  - `--mm-encoder-tp-mode weights --limit-mm-per-prompt ...`, `--middleware prompt_guard.middleware`
  - `--reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml --enable-prompt-tokens-details`
- Environment: see [`rtx-decode.env`](../configs/rtx-decode.env). Highlights:
  - `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NCCL_P2P_LEVEL=SYS`, `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`
  - K8/bfp4 mixed cache: `RTXOPT_K8V4=bfp4`, `RTXOPT_K8V4_FAST=1`, `RTXOPT_KV4_3D=1`, `RTXOPT_KV4_3D_SEGS=32`
  - Draft/sampling: `RTXOPT_DRAFT_HEAD_Q=shared`, `RTXOPT_DRAFT_VOCAB=65536`, `RTXOPT_DRAFT_VOCAB_FILE=${DRAFT_VOCAB_FILE}` (a `.npy` ranking with a `.json` sidecar; production used a private traffic-derived ranking, the public stack uses `packages.draft-vocab-public`), `RTXOPT_LMHEAD_Q8=1`, `RTXOPT_PROB_DRAFT=1`, `RTXOPT_SEQLEN_BOUNDS=1`, `RTXOPT_FI_FA2_SPEC=1`, `RTXOPT_TOPK_GATHER=1`
  - Collectives: `RTXOPT_AR_PACE=map`, `RTXOPT_AR_PACE_MAP=4-8:PACE_L4,9-64:PACE_REL`, `RTXOPT_AR_PACE_STAGED=1`
  - Native kernels: `RTXOPT_MARLIN_F16ACC=v3`, `RTXOPT_K8V4_FASTDEQ_ALL=1`, `RTXOPT_K8V4_FASTDEQ_F16=1`, `RTXOPT_SAMPLE_SPARSE=1`, `RTXOPT_FAST_DRAFT_TOPK=1`, `RTXOPT_AR_Q8=map`, `RTXOPT_AR_Q8_MAP=16:Q8ALIGN_L4,24-64:Q4ALIGN_L0`, `RTXOPT_AR_Q8_SO=${PD_ROOT}/pd-split/rtxopt/fi_ipc_rtx/prebuilt/pcie_ipc_comm_rtx_bw80_v3.so` (built from source by `packages.rtxopt`)
  - `RTXOPT_EMBED_HOST=1`, `RTXOPT_FAST_DRAFT_TOPK=1`, `RTXOPT_SAMPLE_SPARSE=1`
- Connector: [`kv-transfer-config.json`](../configs/kv-transfer-config.json) combines:
  1. `TTHandoffConnector`, source `{kind: broker, name: pd-handoff}`, `mtp_kv_import: true`, `divergent_hits: true`, `fill_timeout_s: 30`, `fill_allow: [http://${TT_HOST}:8000, http://${TT_HOST}:8001, http://127.0.0.1:${ROUTER_PORT}]` (exact scheme/host/port; the JSON file is the authority), `load_timeout_s: 300`, `kv_role: kv_consumer`.
  2. `OffloadingConnector` with `PrivateCPUOffloadingSpec`, `cpu_bytes_to_use: 34359738368` (32 GiB).
  - `kv_load_failure_policy: recompute`.
- Boot check: all `EXPECT_BANNERS` from the current boot are present on every TP worker (`RTXOPT_AR_PACE`, `RTXOPT_TOPK_GATHER`, `RTXOPT_EMBED_HOST`, `RTXOPT_LMHEAD_Q8`, `RTXOPT_DRAFT_HEAD_Q`, `RTXOPT_KV4_3D`, `RTXOPT_K8V4`, `RTXOPT_MARLIN_F16ACC=v3`, `RTXOPT_K8V4_FASTDEQ_F16`, `RTXOPT_SAMPLE_SPARSE`, `RTXOPT_FAST_DRAFT_TOPK`, `RTXOPT_AR_Q8`); `/health` 200; real completion on `:8765`.

## Broker

- `configs/broker.env`: `PD_BROKER_PORT=18731`, `PD_ARENA_MB=24576`, `PD_RANKS=4`, `PD_BROKER_NAME=pd-handoff`, `PD_BROKER_ARGS="--ttl-held-s 1800"`.
- Start before decode. Abstract Unix socket `@pd-handoff` is local to the decode host; TCP receiver `18731` accepts export streams from the allowed TT host.

## Router

- The exact router argv is [`configs/router.args.json`](../configs/router.args.json); [`configs/router.env`](../configs/router.env) holds the environment. `scripts/start-router.sh` and the NixOS module expand the `${...}` placeholders into one argv array; the policy is fixed in the args.
- Policy highlights:
  - `--threshold 0 --tt-handoff --tt-mtp-kv --handoff-mode n1 --export-prefix delta --delta-margin 2144 --rtx-local-delta 0`
  - `--kv-events-endpoint tcp://127.0.0.1:5557` reads the RTX KV events for the delta prefix (falls back to `pd/tracker.py` until the first event)
  - `--tt-max-inflight 1 --tt-queue sjf --rescue-lost-handoff --handoff-wait-s 120 --rtx-host-tokens 987000 --rtx-max-model-len 262144`
  - `--adaptive --tt-decode-cap 4 --adaptive-margin-in 0.9 --adaptive-rem-model cond --adaptive-prefix-aware --adaptive-rtx-max-seqs 16 --adaptive-rtx-busy-seqs 8 --adaptive-rtx-tg 12:69.5/48.4,16:54.0/38.8 --adaptive-kv-committed --adaptive-kv-overflow-tt --adaptive-slot-wait-model queue --adaptive-overflow-policy cost --adaptive-tt-last-resort --adaptive-rtx-queue-wait-min-s 60 --adaptive-admission-hold --admission-order fifo`
  - `--tt-breaker --tt-drain --tt-hold-allow ${TT_HOST} --vision-pd --vision-pd-max-inflight 2 --vision-tt-direct`
  - `--tt-hold-allow ${TT_HOST}`: the client address that may call `POST /router/tt-hold`; without the flag, only loopback may. The router compares it with the peer IP address of the request, so `TT_HOST` must be the TT host's IP address on the link, not a host name. The TT unit uses the endpoint to drain the router before a planned stop ([operation](operation.md#planned-tt-stop-drain-hold)).
  - `--tt-url http://${TT_HOST}:8000`, `--rtx-url http://127.0.0.1:8765`, `--handoff-target ${DECODE_HOST}:${PD_BROKER_PORT}` (18731), `--link-mbs 2819`, `--fill-url http://127.0.0.1:${ROUTER_PORT}/pd/fill` (8790)
  - Public names: `qwen3.8-27b-tt`, `qwen3.8-27b-pd`. Control aliases configured by the deployment: TT end-to-end and RTX-only.
  - Logs: JSONL per request + optional token log directory. Keep token logs on the decode host and aggregate only.

## Defaults and placeholders

`configs/*.env` and the JSON args are templates. The launchers (`scripts/start-*.sh`) and the NixOS modules expand them; if you launch by hand, replace every placeholder:

- `${TT_HOST}`, `${DECODE_HOST}`, `${ROUTER_HOST}` with your addresses (`--tt-hold-allow` needs the TT host's IP address, not a host name)
- `${TT_PORT}` (8000), `${RTX_PORT}` (8765), `${ROUTER_PORT}` (8790), `${PD_BROKER_PORT}` (18731) with your ports; the broker target allowlist and `--handoff-target` must use the same broker port
- `${MODEL_DIR}` with the checkpoint directory (TT packed checkpoint on the TT host; decode snapshot on the decode host)
- `${PD_ROOT}` with the decode runtime root (code, logs, caches, model snapshots)
- `${TOKENIZER_DIR}` with the decode checkpoint snapshot (the same directory as the decode model)
- `${TT_CACHE_DIR}`, `${TT_METAL_CACHE}`, `${MTP_WEIGHTS_DIR}` with persistent local paths (`MTP_WEIGHTS_DIR` is the TT checkpoint snapshot in this configuration)
- `${PREFIX_MAX_SNAPSHOTS}` with the TT prefix snapshot budget (production uses `auto`)
- `${DRAFT_VOCAB_FILE}` with the draft vocabulary ranking generated for your checkpoint/traffic (a `.npy` with a `.json` sidecar; for example `nix build .#draft-vocab-public`)

No placeholder may point at the lab or another user's installation.
