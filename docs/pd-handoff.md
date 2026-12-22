# TT→NV P/D handoff protocol and layout

This document is the public contract between the TT prefill producer
(`tt-image/patches/prod-local-plugin/src/vllm_tt_plugin/pd_export.py`), the
router and broker (`pd/router.py`, `pd/broker.py`), and the NVIDIA decode
consumer (`pd/tt_handoff_connector.py`). It is also the format proposed for the
heterogeneous handoff in `tenstorrent/vllm-tt-plugin`.

## Roles and flow

1. The router tokenizes the request and decides the route.
2. For a TT handoff it sends TT `prompt[:n]` (normally `n = N - 1`, the N−1
   rule) with `max_tokens=1` and `kv_transfer_params.pd_export`:
   `{req_id, target, prefix_tokens, mtp_kv?, next_token?, visual_n1?}`.
3. TT prefills, and as each 2048-token block completes, streams that block's
   attention KV (and at the end the GDN state, optional MTP KV, and `END`) over
   one TCP stream to the decode host broker.
4. The broker stores the frames in a bounded `memfd` arena. Decode workers map
   the arena and `TTHandoffConnector` imports the frames into the GPU's paged
   KV cache and mamba state slot.
5. The router sends the client's request to the decode server with
   `kv_transfer_params {tt_handoff, n_tokens = n, prefix_tokens}`.

`n <= N - 1`: the decode engine computes the last prompt token (and samples the
first output token) from the imported state. This avoids a decode-side prefill
of a long tail.

## Wire format

One TCP stream per request, little-endian, length-prefixed frames:

```text
u32 kind | u64 payload_len | payload
```

`payload_len` counts the payload bytes after the 12-byte frame header (`u32 kind | u64 payload_len`).

| kind | name | payload |
| ---: | --- | --- |
| 1 | `MANIFEST` | UTF-8 JSON |
| 2 | `KV_BLOCK` | JSON header + `\n` + raw packed TT tile stream |
| 3 | `GDN_STATE` | JSON header + `\n` + raw bf16 state |
| 4 | `MTP_TAIL` | JSON header + `\n` + raw bf16 `[T, hidden]` |
| 5 | `END` | UTF-8 JSON |
| 6 | `ERROR` | UTF-8 JSON `{"error": "..."}` |
| 7 | `RESUME` | receiver→sender JSON `{"req_id", "have": [frame keys]}` |
| 8 | `DONE` | receiver→sender JSON `{"req_id", "ok", "missing": [...]}` |
| 9 | `MTP_KV` | JSON header + `\n` + raw packed TT tile stream (v1.1) |

Data-frame headers carry `xxh64`: the lowercase 16-hex-digit XXH64 (seed 0) of
the raw bytes after the header newline. A frame key is:

- `kv/<block>/<card>/<layer>/<k|v>`
- `gdn/<card>/<layer>/<rec|conv>`
- `mtp`
- `mtp_kv/<block>/<card>/<k|v>`

`block` is the absolute TT block id (block `b` covers tokens
`[b * tt_block, (b + 1) * tt_block)`).

### MANIFEST

The manifest describes what the stream must contain. Fields used by the
current producer and consumer:

```json
{
  "v": 1,
  "wire_minor": 1,
  "req_id": "...",
  "model": "...",
  "token_ids": [0, 1, 2],
  "n_tokens": 1024,
  "prefix_tokens": 0,
  "tt_block": 2048,
  "cards": 2,
  "kv": {
    "layers": 16,
    "nkv_per_card": 2,
    "head_dim": 256,
    "k_fmt": "bfp8_b",
    "v_fmt": "bfp4_b",
    "layer_index": "attention ordinal (model layer 4*l+3)",
    "valid_tokens_last_block": 1024
  },
  "gdn": {
    "layers": 48,
    "state_dtype": "bf16",
    "conv_rows": 4,
    "state_pos": 1024,
    "rec_per_card": "[Nv_local=24, Dk=128, Dv=128]",
    "conv_per_card": "[4, qkv_dim_tp=5120]"
  },
  "mtp_tail": null,
  "layout_version": 1,
  "hash": "xxh64",
  "mustfail": false
}
```

`prefix_tokens` is the start of the exported attention span, a multiple of
`tt_block`. `token_ids[:n_tokens]` is the prefix TT actually prefilled.
`gdn.state_pos` equals `n_tokens`.

### KV_BLOCK and MTP_KV

One frame carries one block of one cache (`k` or `v`) of one attention layer
on one card. The raw payload is TT's packed tile stream for the matrix
`[nkv_local * tt_block, head_dim]`:

- rows are `local_head * tt_block + token`;
- a tile is 32×32; `bfp8_b` is 1088 bytes/tile, `bfp4_b` is 576 bytes/tile;
- tiles are row-major over the matrix.

For Qwen3.8-27B: 16 full-attention layers, 4 KV heads split across 2 cards
(2 per card), `head_dim=256`, K `bfp8_b`, V `bfp4_b` — 26,624 bytes per token
across all 16 layers (17,408 K + 9,216 V). `kv.layer_index` is a descriptive
string from the producer (`attention ordinal (model layer 4*l+3)`); the
consumer validates `kv.layers`, `kv.nkv_per_card` and `kv.head_dim`, and maps
model attention layers from the engine's own layer list.

`MTP_KV` uses the same tile layout for the MTP draft layer's KV. Row `p` of
block `b` is position `b * tt_block + p` in vLLM's drafter convention: the MTP
layer's K/V for `(h_p, tok_{p+1})` with RoPE at position `p`. The last row pairs
`h_{n-1}` with the prompt token TT was not given (`pd_export.next_token`) when
present, otherwise with TT's argmax. The blocks sent are listed in `END` as
`mtp_kv_blocks` (TT may warm fewer than requested); `END` may also report
`mtp_kv_origin`, `mtp_kv_last_token`, `mtp_kv_tt_hit`, or `mtp_kv_skipped`.

### GDN_STATE

One frame per GDN layer and card:

- `rec`: bf16 `[nv/cards, d_k, d_v]` in TT's per-card head order. For Qwen3.8:
  `nv=48`, `d_k=d_v=128`, 24 local value heads per card.
- `conv`: bf16 `[4, 1, qkv_dim/cards]` in the consumer view; the producer's payload header records shape `[4, qkv_dim/cards]` (`[4, 5120]` for Qwen3.8), the four rows of TT's conv state in list order, channels `[q_local | k_local | v_local]`.

The consumer mapping (`pd/layout.py`, `pd/state_import.py`) is:

- TT KV heads are split contiguously across cards; GPU TP ranks hold
  contiguous HF KV heads (`TTLayout` can override both with an explicit map).
- GDN value heads are mapped the same way; the GPU mamba state is
  `[nv/tp, d_v, d_k]` (TT's `[d_k, d_v]` is transposed when `rec_axes="kv"`).
- TT conv rows `(1, 2, 3)` are the GPU's `kernel-1=3` live rows, oldest first.
- TT conv channels are `[q_local | k_local | v_local]`; the importer regroups
  them into `[q_rank | k_rank | v_rank]` for the rank.

### END

`END` reports the number of TT blocks sent (`blocks`), `kv_frames`, `frames`,
`ok`, and for v1.1 `mtp_kv_blocks` (plus the optional MTP diagnostics above).
The broker and connector judge completeness with `wire.expected_keys(manifest,
end)`, not just the frame count.

### Resume

After a dropped connection the sender reconnects and re-sends the MANIFEST.
The receiver replies `RESUME {"have": [...]}`; the sender skips those frames
and continues. A hash mismatch is answered with `ERROR` and a close so the
frame is re-sent. The broker holds a handoff until its consumer releases it or
its TTL expires.

## Delta export and fills

`--export-prefix delta` asks TT to ship only `[prefix_tokens, n_tokens)` plus
the full GDN state (and MTP KV when enabled). The router takes the decode GPU's
resident attention prefix from vLLM's ZMQ KV events (`--kv-events-config` on the
RTX server and `--kv-events-endpoint` on the router; `pd/kv_events.py`). If the
events have not arrived yet or the endpoint is not configured, it falls back to
the capacity/LRU `PrefixTracker` estimate (`pd/tracker.py`). The connector
verifies the actual hit. If the GPU's attention hit is below `prefix_tokens`,
the connector requests a bounded fill export from an allowlisted TT URL
(`fill_allow` compares scheme, host and port exactly; no prefix matching). A
failed fill fails the load, and `kv_load_failure_policy=recompute` prefills
locally rather than reusing bad state. A dropped or reordered KV-event batch
clears the index: the router under-reports a hit (ships more KV), never
over-reports it.

## Broker and transport

- TCP receiver on the decode host, default port 18731, bound to the direct
  link. The target allowlist on TT is `QWEN36_PD_EXPORT_TARGET_ALLOW` (exact
  `host:port`).
- Frames land in a `memfd` arena (`PD_ARENA_MB`, 24 GiB in production) shared
  with decode workers through the abstract Unix socket `@pd-handoff`.
- `PD_SOCK_BUF_MB` (default 8) sets socket buffers; `PD_STREAMS` (default 1)
  selects parallel TCP streams. The production 40 GbE link measured ~2.8 GB/s
  application-level; a cold 32k handoff is ~1 GB.
- `ttl_s` / `ttl_held_s` bound abandoned and held handoffs. Pressure eviction
  frees the oldest complete unclaimed handoff; a claimed handoff is never
  evicted.

## Security scope

The protocol is for a trusted point-to-point link. It has per-frame XXH64
integrity checks and an exact target allowlist, but no authentication,
encryption or TLS. Do not expose the broker port to an untrusted network.

## Where the exporter source differs

The TT exporter ships inside the pinned image (`tt-image/patches/prod-local-plugin/src/vllm_tt_plugin/pd_export.py`). Its comments still cite unpublished design notes (`PD-SPLIT-DESIGN`, `PD-BUILD-CONTRACT`) and a lab helper (`tools/pd-split/pdsplit.py`); this page replaces the design notes, and the public control plane carries its own tile decoder as `pd/bfp_unpack.py:unpack_tiles`. The exporter is part of the pinned image layer 22 (`tt-image/pins.json`), so its comments change only with the next image push. The same applies to a few `PD-SPLIT-DESIGN` section references in `rtx/rtxopt/*.py` comments.
