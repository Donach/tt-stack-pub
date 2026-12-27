"""TP=2 Hybrid Paged KV Cache (39x SWA-2048 BF16 ring + 13x Global BFP8/K8V4)
and direct binary `/pd/export` serializer wire-compatible with the Muse
`tools/muse-glimmer/rtx/tp4_kv_adapter.py::parse_tt_pd_export`.

TP=2 KV sharding:
  - Total KV heads = 2 -> Chip 0 owns KV head 0, Chip 1 owns KV head 1 (zero duplication).
  - Per-chip paged cache shape: [num_pages, 1, PAGE_SIZE (64), 128].
  - On `/pd/export`, Chip 0 [rows, 128] and Chip 1 [rows, 128] are concatenated along
    the last dim to produce [rows, 2 * 128] bf16 in HF half-split (`rotate_half`) order,
    which vLLM TP=4 imports directly with zero K permutation and zero Hadamard rotation.
"""
from __future__ import annotations

import json
import math
import struct
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Sequence

from .swa_exact import msa128_build_indices_rows

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

PAGE_SIZE = 64
SWA_WINDOW = 2048
NUM_KV_HEADS = 2
HEAD_DIM = 128


def swa_ring_pages(sliding_window: int = SWA_WINDOW, page_size: int = PAGE_SIZE) -> int:
    # +2 extra pages for safe ring wrap-around during chunked prefill + tree verify
    return math.ceil(sliding_window / page_size) + 2


def pack_pd_export_payload(
    *,
    n_tokens: int,
    layer_kv: dict[int, tuple[str, int, bytes, bytes]],
    next_token: int = 0,
    model_id: str = "meta-models/Muse-Glimmer-1.5-30B",
    kv_dtype: str = "bf16",
) -> bytes:
    """Serialize TP=2 KV layers into the exact `/pd/export` wire format consumed by
    the Muse Protocol V2 adapter.

    Args:
      n_tokens: prompt length in tokens.
      layer_kv: `{layer_idx: (kind, start, k_bytes, v_bytes)}` where
                `kind` is `"swa"` or `"global"`, `start` is logical start pos,
                and `k_bytes` / `v_bytes` are raw bf16 (2 B/elem) or fp8_e4m3fn
                (1 B/elem) bytes of shape `[rows, 2 * 128]`.
    """
    use_fp8 = kv_dtype.lower() in ("fp8", "fp8_e4m3", "fp8_e4m3fn", "float8_e4m3fn")
    width = NUM_KV_HEADS * HEAD_DIM
    row_bytes = width * (1 if use_fp8 else 2)
    meta_list = []
    blobs: list[bytes] = []
    off = 0
    for li in sorted(layer_kv):
        kind, start, k_bytes, v_bytes = layer_kv[li]
        if len(k_bytes) != len(v_bytes) or len(k_bytes) % row_bytes != 0:
            raise ValueError(f"Layer {li}: invalid {kv_dtype} blob sizes k={len(k_bytes)} v={len(v_bytes)}")
        rows = len(k_bytes) // row_bytes
        kb, vb = len(k_bytes), len(v_bytes)
        meta_list.append({
            "layer": int(li),
            "kind": kind,
            "start": int(start),
            "rows": int(rows),
            "width": width,
            "k": [off, kb],
            "v": [off + kb, vb],
        })
        blobs.append(k_bytes)
        blobs.append(v_bytes)
        off += kb + vb

    header = {
        "version": 1,
        "model": model_id,
        "tp_source": 2,
        "n_tokens": int(n_tokens),
        "next_token": int(next_token),
        "kv_order": "hf_half_split",
        "kv_dtype": "fp8_e4m3fn" if use_fp8 else "bf16",
        "layers": meta_list,
    }
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<I", len(hbytes)) + hbytes + b"".join(blobs)


def unpack_pd_export_payload(buf: bytes) -> tuple[dict, dict[int, tuple[dict, bytes, bytes]]]:
    """Inverse of `pack_pd_export_payload` (pure-Python, zero numpy/torch dependency)."""
    (hlen,) = struct.unpack_from("<I", buf, 0)
    header = json.loads(buf[4 : 4 + hlen].decode("utf-8"))
    base = 4 + hlen
    layers: dict[int, tuple[dict, bytes, bytes]] = {}
    for meta in header["layers"]:
        ko, kn = meta["k"]
        vo, vn = meta["v"]
        layers[int(meta["layer"])] = (
            meta,
            buf[base + ko : base + ko + kn],
            buf[base + vo : base + vo + vn],
        )
    return header, layers


class MuseTP2KVCache:
    """Device-resident hybrid paged KV cache across 2x Blackhole P150a (1 KV head/chip)."""

    def __init__(
        self,
        mesh_device,
        *,
        layer_types: Sequence[str],
        max_seq_len: int = 131072,
        kv_dtype_mode: str = "hybrid",
        sliding_window: int = SWA_WINDOW,
    ):
        import torch
        import ttnn

        self.mesh_device = mesh_device
        self.layer_types = tuple(layer_types)
        self.max_seq_len = int(max_seq_len)
        self.kv_dtype_mode = kv_dtype_mode
        self.sliding_window = int(sliding_window)

        global_pages = math.ceil(max_seq_len / PAGE_SIZE)
        # Keep window + one 2048-token prefill chunk simultaneously so multi-chunk prefill
        # never overwrites the previous window before SWA attention consumes it.
        swa_pages = max(swa_ring_pages(sliding_window, PAGE_SIZE), math.ceil((sliding_window + 2048) / PAGE_SIZE) + 2)
        self.global_pages = global_pages
        self.swa_pages = swa_pages

        if kv_dtype_mode == "bf16":
            gk_dt, gv_dt = ttnn.bfloat16, ttnn.bfloat16
        elif kv_dtype_mode == "k8v4":
            gk_dt, gv_dt = ttnn.bfloat8_b, ttnn.bfloat4_b
        else:  # hybrid (default): BFP8 global KV + BF16 SWA
            gk_dt, gv_dt = ttnn.bfloat8_b, ttnn.bfloat8_b

        self.caches: list[tuple[object, object]] = []
        self.populated_layers: set[int] = set()
        self.populated_tokens: int = 0
        self._page_tables: dict[int, object] = {}
        self.swa_prev_kv: dict[int, tuple[object, object]] = {}
        self._swa_msa_idx_cache: dict[tuple[int, int, int], object] = {}
        self._pipe_pool: ThreadPoolExecutor | None = None
        self._pipe_futures: list[Future] = []
        self._pipe_staged: list[tuple] = []
        self._pipe_stage_batch: int = 8
        self._pipe_n_tokens: int = 0
        self._pipe_dtype: str = "fp8"
        self._pipe_buf: bytearray | None = None
        self._pipe_hdr_reserve: int = 8192
        self._pipe_layer_offsets: dict[int, tuple[int, int, int]] = {}
        self._pipe_meta: list[dict] = []
        self._pipe_total_bytes: int = 0
        self._pipe_on_chunk_ready = None
        mapper = ttnn.ReplicateTensorToMesh(mesh_device)
        for lt in self.layer_types:
            is_swa = lt == "sliding_attention"
            npages = swa_pages if is_swa else global_pages
            k_dt = ttnn.bfloat16 if is_swa else gk_dt
            v_dt = ttnn.bfloat16 if is_swa else gv_dt
            zeros = torch.zeros((npages, 1, PAGE_SIZE, HEAD_DIM), dtype=torch.bfloat16)
            k_buf = ttnn.from_torch(
                zeros, device=mesh_device, dtype=k_dt, layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper,
            )
            v_buf = ttnn.from_torch(
                zeros, device=mesh_device, dtype=v_dt, layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper,
            )
            self.caches.append((k_buf, v_buf))

    def _seq_page_table(self, num_pages: int):
        import torch
        import ttnn

        pt = self._page_tables.get(num_pages)
        if pt is None:
            ids = torch.arange(num_pages, dtype=torch.int32).reshape(1, num_pages)
            pt = ttnn.from_torch(
                ids,
                device=self.mesh_device,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            )
            self._page_tables[num_pages] = pt
        return pt

    def write_prefill_kv(self, layer_idx: int, k_tt, v_tt, *, start_pos: int = 0, n_tokens: int | None = None) -> bool:
        """Write prefill K/V `[1, 1, S_padded, 128]` into the paged KV cache for `layer_idx`.

        Returns True if `kv_cache` took ownership of `(k_tt, v_tt)` for lifetime-safe
        asynchronous D2H staging (caller must NOT deallocate them).
        """
        import ttnn

        if start_pos % PAGE_SIZE != 0:
            raise ValueError(f"start_pos={start_pos} must be a multiple of PAGE_SIZE={PAGE_SIZE}")
        k_buf, v_buf = self.caches[layer_idx]
        is_swa = self.layer_types[layer_idx] == "sliding_attention"
        seq_rows = int(k_tt.shape[2])
        num_pages = math.ceil(seq_rows / PAGE_SIZE)
        first_page = start_pos // PAGE_SIZE
        # During pipelined P/D export, multi-chunk SWA reads from swa_prev_kv (msa128 or
        # chunked_sdpa) and exports directly from k_tt/v_tt, so filling the 66-page SWA ring is redundant.
        if not (is_swa and self._pipe_pool is not None):
            k_in = ttnn.typecast(k_tt, k_buf.dtype) if k_tt.dtype != k_buf.dtype else k_tt
            v_in = ttnn.typecast(v_tt, v_buf.dtype) if v_tt.dtype != v_buf.dtype else v_tt
            try:
                if is_swa:
                    cap_pages = self.swa_pages
                    pt_key = ("swa", cap_pages, first_page, num_pages)
                    pt = self._page_tables.get(pt_key)
                    if pt is None:
                        page_ids = [(first_page + i) % cap_pages for i in range(num_pages)]
                        import torch
                        pt = ttnn.from_torch(
                            torch.tensor(page_ids, dtype=torch.int32).reshape(1, num_pages),
                            device=self.mesh_device,
                            dtype=ttnn.int32,
                            layout=ttnn.ROW_MAJOR_LAYOUT,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
                        )
                        self._page_tables[pt_key] = pt
                    ttnn.experimental.paged_fill_cache(k_buf, k_in, pt, batch_idx=0)
                    ttnn.experimental.paged_fill_cache(v_buf, v_in, pt, batch_idx=0)
                else:
                    pt_key = ("glob", first_page, num_pages)
                    chunk_pt = self._page_tables.get(pt_key)
                    if chunk_pt is None:
                        full_pt = self._seq_page_table(self.global_pages)
                        chunk_pt = ttnn.slice(full_pt, [0, first_page], [1, first_page + num_pages])
                        self._page_tables[pt_key] = chunk_pt
                    ttnn.experimental.paged_fill_cache(k_buf, k_in, chunk_pt, batch_idx=0)
                    ttnn.experimental.paged_fill_cache(v_buf, v_in, chunk_pt, batch_idx=0)
            finally:
                if k_in is not k_tt:
                    k_in.deallocate(True)
                if v_in is not v_tt:
                    v_in.deallocate(True)
        self.populated_layers.add(layer_idx)
        n_real = n_tokens if n_tokens is not None else seq_rows
        end_pos = start_pos + n_real
        self.populated_tokens = max(self.populated_tokens, end_pos)
        if self._pipe_pool is not None:
            return self._enqueue_pipelined_chunk(layer_idx, k_tt, v_tt, start_pos=start_pos, n_real=n_real)
        return False

    def clear_swa_prev_kv(self) -> None:
        """Deallocate temporary previous-chunk SWA K/V tensors held during multi-chunk prefill."""
        for k_t, v_t in self.swa_prev_kv.values():
            k_t.deallocate(True)
            v_t.deallocate(True)
        self.swa_prev_kv.clear()

    def get_swa_msa_indices(self, rows: int, *, prev_len: int, window: int, block_size: int = 128):
        """Cached [1, 1, rows, TOPK] uint32 block-ID table for legacy SWA via sparse_sdpa_msa.

        block_size=128 (TOPK=32) runs at 2.735 ms/call vs 4.802 ms/call for block_size=64 (-80.6 ms / 39L).
        Note: whole-block selection leaks up to 127 expired tokens at the left window edge
        (see swa_exact.msa_expired_leak_count); MUSE_TP2_SWA_EXACT_MODE=chunked_sdpa is the
        exact token-level path.
        """
        import torch
        import ttnn

        key = (int(rows), int(prev_len), int(window), int(block_size))
        cached = self._swa_msa_idx_cache.get(key)
        if cached is not None:
            return cached
        rows_idx, topk = msa128_build_indices_rows(
            rows, prev_len=prev_len, window=window, block_size=block_size
        )
        idx = torch.tensor(rows_idx, dtype=torch.int32).reshape(1, 1, int(rows), int(topk))  # 64B aligned topk
        idx_tt = ttnn.from_torch(
            idx.view(torch.uint32),
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )
        self._swa_msa_idx_cache[key] = idx_tt
        return idx_tt

    def start_pipelined_export(
        self,
        n_tokens: int,
        *,
        export_dtype: str = "fp8",
        workers: int = 4,
        on_chunk_ready=None,
        dflash_ctx_window: int = 0,
        hidden_size: int = 6656,
    ) -> dict:
        """Enable overlapped per-layer, per-chunk direct D2H + zero-copy FP8 packing.

        Pre-allocates ONE contiguous output buffer with known per-layer offsets so all
        8 worker threads write FP8 chunks directly in-place (zero `b"".join` / 68 MB memcpy
        at `finish_pipelined_export`). When `on_chunk_ready` is provided, each worker
        invokes `on_chunk_ready(k_off, chunk_nbytes, v_off, chunk_nbytes)` immediately
        after packing so a TCP sender thread can stream chunks during prefill.
        """
        if self._pipe_pool is None:
            self._pipe_pool = ThreadPoolExecutor(max_workers=workers)
        self._pipe_futures = []
        self._pipe_staged = []
        self._pipe_n_tokens = int(n_tokens)
        self._pipe_dtype = export_dtype
        self._pipe_on_chunk_ready = on_chunk_ready
        use_fp8 = export_dtype.lower() in ("fp8", "fp8_e4m3", "fp8_e4m3fn", "float8_e4m3fn")
        width = NUM_KV_HEADS * HEAD_DIM
        row_bytes = width * (1 if use_fp8 else 2)
        meta_list: list[dict] = []
        offsets: dict[int, tuple[int, int, int]] = {}
        off = 0
        for li, lt in enumerate(self.layer_types):
            is_swa = lt == "sliding_attention"
            rows = self.sliding_window if (is_swa and n_tokens > self.sliding_window) else n_tokens
            logical_start = (n_tokens - rows) if (is_swa and n_tokens > self.sliding_window) else 0
            nbytes = rows * row_bytes
            offsets[li] = (logical_start, off, off + nbytes)
            meta_list.append({
                "layer": int(li),
                "kind": "swa" if is_swa else "global",
                "start": int(logical_start),
                "rows": int(rows),
                "width": width,
                "k": [off, nbytes],
                "v": [off + nbytes, nbytes],
            })
            off += 2 * nbytes
        self._pipe_layer_offsets = offsets
        self._pipe_meta = meta_list
        self._pipe_dflash_ctx: dict | None = None
        if dflash_ctx_window > 0:
            ctx_rows = min(int(n_tokens), int(dflash_ctx_window))
            ctx_start = int(n_tokens) - ctx_rows
            ctx_nbytes = ctx_rows * int(hidden_size) * 2  # bf16
            self._pipe_dflash_ctx = {
                "start": ctx_start,
                "rows": ctx_rows,
                "dim": int(hidden_size),
                "dtype": "bf16",
                "off": off,
                "nbytes": ctx_nbytes,
            }
            off += ctx_nbytes
        self._pipe_total_bytes = off
        self._pipe_hdr_reserve = 8192
        needed = self._pipe_hdr_reserve + off
        if self._pipe_buf is None or len(self._pipe_buf) != needed:
            self._pipe_buf = bytearray(needed)
        meta_out = {
            "version": 2,
            "model": "meta-models/Muse-Glimmer-1.5-30B",
            "tp_source": 2,
            "n_tokens": int(self._pipe_n_tokens),
            "kv_order": "hf_half_split",
            "kv_dtype": "fp8_e4m3fn" if use_fp8 else "bf16",
            "total_payload_bytes": int(off),
            "layers": meta_list,
        }
        if self._pipe_dflash_ctx is not None:
            meta_out["dflash_ctx"] = self._pipe_dflash_ctx
        return meta_out

    def write_dflash_ctx_chunk(self, ctx_tt, *, start_pos: int, n_real: int) -> None:
        """Copy the retained slice of replicated BF16 DFlash-2 context hidden states `[1, 1, S, H]`
        into `_pipe_buf` and stream it over Protocol V2."""
        if self._pipe_dflash_ctx is None or self._pipe_buf is None:
            return
        import torch
        import ttnn

        dctx = self._pipe_dflash_ctx
        ctx_start = int(dctx["start"])
        ctx_end = ctx_start + int(dctx["rows"])
        lo = max(start_pos, ctx_start)
        hi = min(start_pos + n_real, ctx_end)
        if hi <= lo:
            return
        dim = int(dctx["dim"])
        local_lo = lo - start_pos
        local_hi = hi - start_pos
        # Replicated across both chips: read chip 0 only
        h0 = ttnn.from_device(ttnn.get_device_tensors(ctx_tt)[0], blocking=True)
        raw = (
            ttnn.to_torch(h0)
            .to(torch.bfloat16)
            .reshape(-1, dim)[local_lo:local_hi]
            .contiguous()
            .view(torch.uint16)
            .numpy()
            .view(np.uint8)
            .reshape(-1)
        )
        byte_off = (lo - ctx_start) * dim * 2
        nbytes = len(raw)
        payload_off = int(dctx["off"]) + byte_off
        dst = self._pipe_hdr_reserve + payload_off
        memoryview(self._pipe_buf)[dst : dst + nbytes] = raw
        if self._pipe_on_chunk_ready is not None:
            self._pipe_on_chunk_ready(payload_off, nbytes, 0, 0)

    def flush_pipelined_stage(self) -> None:
        """Synchronize all staged non-blocking D2H transfers once, free their device
        sources safely, and dispatch completed host buffers to the FP8 packer pool."""
        if not self._pipe_staged:
            return
        import torch
        import ttnn

        staged = self._pipe_staged
        self._pipe_staged = []
        ttnn.synchronize_device(self.mesh_device)
        buf = self._pipe_buf
        assert buf is not None
        hdr_res = self._pipe_hdr_reserve
        on_ready = self._pipe_on_chunk_ready
        use_fp8 = self._pipe_dtype.lower() in ("fp8", "fp8_e4m3", "fp8_e4m3fn", "float8_e4m3fn")
        for k_dev, v_dev, k_host, v_host, local_lo, local_hi, k_base, v_base, chunk_byte_off, chunk_nbytes in staged:
            k_dev.deallocate(True)
            v_dev.deallocate(True)
            k_payload_off = k_base + chunk_byte_off
            v_payload_off = v_base + chunk_byte_off

            def _pack_chunk_inplace(
                k_host=k_host,
                v_host=v_host,
                local_lo=local_lo,
                local_hi=local_hi,
                k_base=k_base,
                v_base=v_base,
                chunk_byte_off=chunk_byte_off,
                chunk_nbytes=chunk_nbytes,
                k_payload_off=k_payload_off,
                v_payload_off=v_payload_off,
            ):
                mv = memoryview(buf)
                for host_shards, base_off in ((k_host, k_base), (v_host, v_base)):
                    parts = [
                        ttnn.to_torch(h_t).to(torch.bfloat16).reshape(-1, HEAD_DIM)[local_lo:local_hi]
                        for h_t in host_shards
                    ]
                    merged = torch.cat(parts, dim=-1).contiguous()
                    if use_fp8:
                        raw = merged.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
                    else:
                        raw = merged.view(torch.uint16).numpy()
                    dst_start = hdr_res + base_off + chunk_byte_off
                    mv[dst_start : dst_start + chunk_nbytes] = raw.view(np.uint8).reshape(-1)
                if on_ready is not None:
                    on_ready(k_payload_off, chunk_nbytes, v_payload_off, chunk_nbytes)

            assert self._pipe_pool is not None
            self._pipe_futures.append(self._pipe_pool.submit(_pack_chunk_inplace))

    def _enqueue_pipelined_chunk(self, layer_idx: int, k_tt, v_tt, *, start_pos: int, n_real: int) -> bool:
        import ttnn

        total = self._pipe_n_tokens
        is_swa = self.layer_types[layer_idx] == "sliding_attention"
        win_start = max(0, total - self.sliding_window) if is_swa else 0
        lo = max(start_pos, win_start)
        hi = min(start_pos + n_real, total)
        if hi <= lo:
            return False

        local_lo = lo - start_pos
        local_hi = hi - start_pos
        # Enqueue non-blocking D2H while retaining k_tt/v_tt until flush_pipelined_stage()
        # synchronizes the device, avoiding both per-layer blocking stalls and use-after-free.
        k_host = [ttnn.from_device(t, blocking=False) for t in ttnn.get_device_tensors(k_tt)]
        v_host = [ttnn.from_device(t, blocking=False) for t in ttnn.get_device_tensors(v_tt)]
        use_fp8 = self._pipe_dtype.lower() in ("fp8", "fp8_e4m3", "fp8_e4m3fn", "float8_e4m3fn")
        width = NUM_KV_HEADS * HEAD_DIM
        row_bytes = width * (1 if use_fp8 else 2)
        logical_start, k_base, v_base = self._pipe_layer_offsets[layer_idx]
        chunk_byte_off = (lo - logical_start) * row_bytes
        chunk_nbytes = (hi - lo) * row_bytes
        # Flush PREVIOUS layers before staging the current layer so the current layer's
        # (k_tt, v_tt) remain allocated through its own SDPA call in layer.py.
        if len(self._pipe_staged) >= self._pipe_stage_batch:
            self.flush_pipelined_stage()
        self._pipe_staged.append(
            (k_tt, v_tt, k_host, v_host, local_lo, local_hi, k_base, v_base, chunk_byte_off, chunk_nbytes)
        )
        return True

    def finish_pipelined_export(self, next_token: int = 0) -> memoryview:
        """Wait for remaining worker futures and prepend the `/pd/export` header in-place (zero-copy)."""
        if self._pipe_pool is None or self._pipe_buf is None:
            raise RuntimeError("start_pipelined_export() was not called before finish_pipelined_export()")
        try:
            self.flush_pipelined_stage()
            for fut in self._pipe_futures:
                fut.result()
            use_fp8 = self._pipe_dtype.lower() in ("fp8", "fp8_e4m3", "fp8_e4m3fn", "float8_e4m3fn")
            header = {
                "version": 1,
                "model": "meta-models/Muse-Glimmer-1.5-30B",
                "tp_source": 2,
                "n_tokens": int(self._pipe_n_tokens),
                "next_token": int(next_token),
                "kv_order": "hf_half_split",
                "kv_dtype": "fp8_e4m3fn" if use_fp8 else "bf16",
                "layers": self._pipe_meta,
            }
            if self._pipe_dflash_ctx is not None:
                header["dflash_ctx"] = self._pipe_dflash_ctx
            hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
            prefix = struct.pack("<I", len(hbytes)) + hbytes
            if len(prefix) > self._pipe_hdr_reserve:
                raise ValueError(f"Header length {len(prefix)} exceeds reserve {self._pipe_hdr_reserve}")
            start = self._pipe_hdr_reserve - len(prefix)
            self._pipe_buf[start : self._pipe_hdr_reserve] = prefix
            return memoryview(self._pipe_buf)[start:]
        finally:
            if self._pipe_staged:
                for entry in self._pipe_staged:
                    entry[0].deallocate(True)
                    entry[1].deallocate(True)
                self._pipe_staged = []
            self._pipe_futures = []
            self._pipe_on_chunk_ready = None

    def export_pd_payload(self, n_tokens: int, next_token: int = 0, *, export_dtype: str = "bf16") -> bytes:
        if len(self.populated_layers) != len(self.layer_types) or self.populated_tokens < n_tokens:
            raise RuntimeError(
                f"KV cache not fully populated (layers={len(self.populated_layers)}/{len(self.layer_types)}, "
                f"populated_tokens={self.populated_tokens}, requested={n_tokens}); refusing to export zero KV"
            )
        layer_kv = {
            li: self.export_layer_kv_bytes(li, n_tokens, export_dtype=export_dtype)
            for li in range(len(self.layer_types))
        }
        return pack_pd_export_payload(
            n_tokens=n_tokens, layer_kv=layer_kv, next_token=next_token, kv_dtype=export_dtype
        )

    def export_layer_kv_bytes(
        self, layer_idx: int, n_tokens: int, *, export_dtype: str = "bf16"
    ) -> tuple[str, int, bytes, bytes]:
        """Pull chip 0 (KV head 0) and chip 1 (KV head 1) for `layer_idx` and pack
        into contiguous `[rows, 2 * 128]` bf16 (or fp8_e4m3fn, 2x smaller wire payload) bytes."""
        import torch
        import ttnn

        is_swa = self.layer_types[layer_idx] == "sliding_attention"
        k_buf, v_buf = self.caches[layer_idx]
        # Slice only populated pages on-device before D2H so max_seq_len=131072 doesn't read empty pages
        if not is_swa:
            need_pages = min(int(k_buf.shape[0]), math.ceil(n_tokens / PAGE_SIZE))
            if need_pages < int(k_buf.shape[0]):
                k_src = ttnn.slice(k_buf, [0, 0, 0, 0], [need_pages, 1, PAGE_SIZE, HEAD_DIM])
                v_src = ttnn.slice(v_buf, [0, 0, 0, 0], [need_pages, 1, PAGE_SIZE, HEAD_DIM])
                try:
                    k_shards = [ttnn.to_torch(t).to(torch.bfloat16) for t in ttnn.get_device_tensors(k_src)]
                    v_shards = [ttnn.to_torch(t).to(torch.bfloat16) for t in ttnn.get_device_tensors(v_src)]
                finally:
                    k_src.deallocate(True)
                    v_src.deallocate(True)
            else:
                k_shards = [ttnn.to_torch(t).to(torch.bfloat16) for t in ttnn.get_device_tensors(k_buf)]
                v_shards = [ttnn.to_torch(t).to(torch.bfloat16) for t in ttnn.get_device_tensors(v_buf)]
        else:
            k_shards = [ttnn.to_torch(t).to(torch.bfloat16) for t in ttnn.get_device_tensors(k_buf)]
            v_shards = [ttnn.to_torch(t).to(torch.bfloat16) for t in ttnn.get_device_tensors(v_buf)]

        if is_swa and n_tokens > self.sliding_window:
            rows = self.sliding_window
            start = n_tokens - rows
        else:
            rows = n_tokens
            start = 0

        use_fp8 = export_dtype.lower() in ("fp8", "fp8_e4m3", "float8_e4m3fn")

        # Flatten [pages, 1, 64, 128] -> [pages*64, 128] and slice valid window
        def _extract(shards):
            parts = []
            for sh in shards:
                flat = sh.reshape(-1, HEAD_DIM)
                if is_swa and n_tokens > self.sliding_window:
                    cap = flat.shape[0]
                    idx = torch.arange(start, start + rows) % cap
                    parts.append(flat[idx])
                else:
                    parts.append(flat[:rows])
            # Concat Chip 0 (head 0) + Chip 1 (head 1) -> [rows, 256]
            merged = torch.cat(parts, dim=-1).contiguous()
            if use_fp8:
                return merged.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).numpy().tobytes()
            return merged.view(torch.uint16).numpy().tobytes()

        return ("swa" if is_swa else "global", start, _extract(k_shards), _extract(v_shards))
