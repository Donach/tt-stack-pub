"""TP=2 Muse Glimmer 1.5 decoder layer for 2x Blackhole P150a (mesh 1x2).

Sharding layout (zero KV replication):
  - Attention wqkv_gate: column-parallel [H, (Q/2 + K/2 + V/2 + Gate/2)] = [6656, 4352] / chip
    (16 Q heads, 1 K head, 1 V head, 16 gate heads per chip)
  - Attention o_proj:    row-parallel [Q/2, H] = [2048, 6656] / chip -> TP=2 AllReduce
  - MLP gate_proj, up_proj: column-parallel [H, I/2] = [6656, 9984] / chip
  - MLP down_proj:       row-parallel [I/2, H] = [9984, 6656] / chip -> TP=2 AllReduce
  - All 4 centered RMSNorms (weight + 1.0): replicated [1, 1, 1, H]
"""
from __future__ import annotations

import sys
import math
from pathlib import Path

import torch
import ttnn

_COL_STREAM_OP_CACHE: dict[tuple[int, int, int, object], object] = {}
_COL_STREAM_BANNER_LOGGED = False


def _get_col_stream_op(mesh_device, k_dim: int, n_dim: int, dtype):
    global _COL_STREAM_BANNER_LOGGED
    key = (id(mesh_device), int(k_dim), int(n_dim), dtype)
    op = _COL_STREAM_OP_CACHE.get(key)
    if op is not None:
        return op
    try:
        from column_stream import DecodeLinear
    except ImportError:
        p = Path(__file__).resolve()
        cands = [p.parent / "mando_kernels"]
        if len(p.parents) > 3:
            cands.append(p.parents[3] / "bench" / "probes" / "mando_kernels")
        for cand in cands:
            if cand.is_dir() and str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
        try:
            from column_stream import DecodeLinear
        except ImportError as exc:
            raise RuntimeError(
                "MUSE_TP2_DECODE_COL_STREAM=1 requested but column_stream.DecodeLinear "
                "could not be imported (mount bench/probes/mando_kernels or set "
                "MUSE_TP2_DECODE_COL_STREAM=0)"
            ) from exc
    # K > 6656 in bfp8 (e.g. wdown [9984, 6656]) exceeds 1.5 MB L1 with buffers=3; use buffers=2
    bufs = 2 if (int(k_dim) > 6656 and dtype == ttnn.bfloat8_b) else 3
    op = DecodeLinear(mesh_device, int(k_dim), int(n_dim), dtype, readers=4, buffers=bufs, fidelity=ttnn.MathFidelity.LoFi)
    _COL_STREAM_OP_CACHE[key] = op
    if not _COL_STREAM_BANNER_LOGGED:
        print(
            "MUSE_TP2_DECODE_COL_STREAM engaged: readers=4 buffers=2/3 (k>6656 bfp8 uses 2)",
            flush=True,
        )
        _COL_STREAM_BANNER_LOGGED = True
    return op

from .ccl import (
    str_to_dtype,
    tp2_all_reduce,
    tp2_compute_config,
    tp2_decode_1d_config,
    tp2_prefill_2d_config,
    tp2_sdpa_compute_config,
)
from .config import MuseTP2Config
from .swa_ops import build_sliding_sdpa_program_config, msa128_attention, sliding_sdpa_attention
from .weights import cached_ttnn_tensor


def _mesh_replicated(mesh_device, tensor: torch.Tensor, dtype):
    return ttnn.from_torch(
        tensor.contiguous(),
        device=mesh_device,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _mesh_sharded(mesh_device, tensor: torch.Tensor, dtype, *, shard_dim: int):
    # Mesh shape is (1, 2): replicate along axis 0, shard along axis 1.
    return ttnn.from_torch(
        tensor.contiguous(),
        device=mesh_device,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(
            mesh_device, dims=(None, shard_dim), mesh_shape=tuple(mesh_device.shape)
        ),
    )


def _centered_norm_weight(mesh_device, w: torch.Tensor):
    eff = (w.float() + 1.0).to(torch.bfloat16).reshape(1, 1, 1, -1)
    return _mesh_replicated(mesh_device, eff, ttnn.bfloat16)


def _centered_norm_weight_rm(mesh_device, w: torch.Tensor):
    """Stick-formatted [1, 1, H//32, 32] ROW_MAJOR weight for 16-core L1-sharded decode RMSNorm."""
    eff = (w.float() + 1.0).to(torch.bfloat16).reshape(1, 1, -1, 32).contiguous()
    return ttnn.from_torch(
        eff,
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _pack_tp2_qkv(
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    v_w: torch.Tensor,
    tp: int = 2,
) -> torch.Tensor:
    """Interleave Q/K/V per TP rank so ShardTensor2dMesh(..., dim=-1) gives
    each chip its exact [Q_r, K_r, V_r] slice of shape [1, 1, H, 2304].
    """
    q_chunks = q_w.transpose(-2, -1).chunk(tp, dim=-1)
    k_chunks = k_w.transpose(-2, -1).chunk(tp, dim=-1)
    v_chunks = v_w.transpose(-2, -1).chunk(tp, dim=-1)
    per_rank = [torch.cat([q_chunks[r], k_chunks[r], v_chunks[r]], dim=-1) for r in range(tp)]
    return torch.cat(per_rank, dim=-1).unsqueeze(0).unsqueeze(0)


def _pack_tp2_qkv_gate(
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    v_w: torch.Tensor,
    g_w: torch.Tensor,
    tp: int = 2,
) -> torch.Tensor:
    """Interleave Q/K/V/Gate per TP rank so ShardTensor2dMesh(..., dim=-1) gives
    each chip its exact [Q_r, K_r, V_r, Gate_r] slice of shape [1, 1, H, 4352].
    """
    q_chunks = q_w.transpose(-2, -1).chunk(tp, dim=-1)
    k_chunks = k_w.transpose(-2, -1).chunk(tp, dim=-1)
    v_chunks = v_w.transpose(-2, -1).chunk(tp, dim=-1)
    g_chunks = g_w.transpose(-2, -1).chunk(tp, dim=-1)
    per_rank = [torch.cat([q_chunks[r], k_chunks[r], v_chunks[r], g_chunks[r]], dim=-1) for r in range(tp)]
    return torch.cat(per_rank, dim=-1).unsqueeze(0).unsqueeze(0)


class MuseTP2DecoderLayer:
    def __init__(
        self,
        mesh_device,
        cfg: MuseTP2Config,
        layer_idx: int,
        layer_state: dict[str, torch.Tensor],
        *,
        cache_dir: Path | None = None,
    ):
        self.mesh_device = mesh_device
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.layer_type = cfg.layer_types[layer_idx]
        self.is_sliding = self.layer_type == "sliding_attention"
        self.uses_rope = cfg.layer_rope_theta[layer_idx] > 0.0

        self.attn_dtype = str_to_dtype(cfg.flags.attn_dtype)
        self.mlp_dtype = str_to_dtype(cfg.flags.mlp_dtype)
        pfx = f"l{layer_idx:02d}"
        _c = lambda name, fn: cached_ttnn_tensor(mesh_device, cache_dir, f"{pfx}_{name}", fn)

        # 4 centered RMSNorms (replicated tiled for prefill + ROW_MAJOR sticks for 16-core L1-sharded decode)
        self.input_ln_w = _c("in_ln", lambda: _centered_norm_weight(mesh_device, layer_state["input_layernorm.weight"]))
        self.post_attn_ln_w = _c("pa_ln", lambda: _centered_norm_weight(mesh_device, layer_state["post_attention_layernorm.weight"]))
        self.pre_ffn_ln_w = _c("pf_ln", lambda: _centered_norm_weight(mesh_device, layer_state["pre_feedforward_layernorm.weight"]))
        self.post_ffn_ln_w = _c("pof_ln", lambda: _centered_norm_weight(mesh_device, layer_state["post_feedforward_layernorm.weight"]))
        self.input_ln_w_rm = _c("in_ln_rm", lambda: _centered_norm_weight_rm(mesh_device, layer_state["input_layernorm.weight"]))
        self.post_attn_ln_w_rm = _c("pa_ln_rm", lambda: _centered_norm_weight_rm(mesh_device, layer_state["post_attention_layernorm.weight"]))
        self.pre_ffn_ln_w_rm = _c("pf_ln_rm", lambda: _centered_norm_weight_rm(mesh_device, layer_state["pre_feedforward_layernorm.weight"]))
        self.post_ffn_ln_w_rm = _c("pof_ln_rm", lambda: _centered_norm_weight_rm(mesh_device, layer_state["post_feedforward_layernorm.weight"]))
        # HiFi4 + fp32_dest_acc_en=True for RMSNorm variance (matches vLLM fp32 RMSNorm & mando2222 dflash2.py:19)
        self.norm_ck = tp2_compute_config(mesh_device, ttnn.bfloat16, fidelity_override="hifi4", fp32_acc=True, packer_l1_acc=False)
        # 16-core (8x2) L1 width-sharded RMSNorm config for M=32 decode (5.26x faster than 1-core interleaved)
        if cfg.hidden_size % (16 * 32) == 0:
            _rn_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 1))})
            self._decode_rn_mc = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(_rn_grid, (32, cfg.hidden_size // 16), ttnn.ShardOrientation.ROW_MAJOR),
            )
            self._decode_rn_pc = ttnn.LayerNormShardedMultiCoreProgramConfig(
                compute_with_storage_grid_size=(8, 2),
                subblock_w=1,
                block_h=1,
                block_w=(cfg.hidden_size // 32) // 16,
                inplace=False,
            )
        else:
            self._decode_rn_mc = None
            self._decode_rn_pc = None

        # Attention weights: separate wqkv + wgate for slice-free prefill (-0.50 ms/L = -52 ms / 4k-52L)
        self.wqkv = _c(
            "wqkv",
            lambda: _mesh_sharded(
                mesh_device,
                _pack_tp2_qkv(
                    layer_state["self_attn.q_proj.weight"],
                    layer_state["self_attn.k_proj.weight"],
                    layer_state["self_attn.v_proj.weight"],
                    tp=cfg.tp_size,
                ),
                self.attn_dtype,
                shard_dim=-1,
            ),
        )
        self.wgate = _c(
            "wgate",
            lambda: _mesh_sharded(
                mesh_device,
                layer_state["self_attn.gate_proj.weight"].transpose(-2, -1).unsqueeze(0).unsqueeze(0),
                self.attn_dtype,
                shard_dim=-1,
            ),
        )
        self.o_proj = _c(
            "o_proj",
            lambda: _mesh_sharded(
                mesh_device,
                layer_state["self_attn.o_proj.weight"].transpose(-2, -1).unsqueeze(0).unsqueeze(0),
                self.attn_dtype,
                shard_dim=-2,
            ),
        )

        # MLP weights: gate_proj & up_proj (col-parallel) + down_proj (row-parallel)
        self.gate_proj = _c(
            "gate_proj",
            lambda: _mesh_sharded(
                mesh_device,
                layer_state["mlp.gate_proj.weight"].transpose(-2, -1).unsqueeze(0).unsqueeze(0),
                self.mlp_dtype,
                shard_dim=-1,
            ),
        )
        self.up_proj = _c(
            "up_proj",
            lambda: _mesh_sharded(
                mesh_device,
                layer_state["mlp.up_proj.weight"].transpose(-2, -1).unsqueeze(0).unsqueeze(0),
                self.mlp_dtype,
                shard_dim=-1,
            ),
        )
        self.down_proj = _c(
            "down_proj",
            lambda: _mesh_sharded(
                mesh_device,
                layer_state["mlp.down_proj.weight"].transpose(-2, -1).unsqueeze(0).unsqueeze(0),
                self.mlp_dtype,
                shard_dim=-2,
            ),
        )

        # Optional Blackhole column-major bank-stream decode copies (390-498 GB/s, rows 1..32)
        # Fuse wqkv + wgate into [6656, 4352] and gate_proj + up_proj into [6656, 19968] for decode
        self._col_weights: dict[int, tuple[object, object]] = {}
        self._col_wqkv_gate: tuple[object, object] | None = None
        self._col_gate_up: tuple[object, object] | None = None
        if cfg.flags.decode_col_stream:
            for cname, w in (("col_o", self.o_proj), ("col_down", self.down_proj)):
                op = _get_col_stream_op(mesh_device, int(w.shape[-2]), int(w.shape[-1]), w.dtype)
                if op is not None:
                    self._col_weights[id(w)] = (op, _c(cname, lambda op=op, w=w: op.weight_from_device(w)))
            op_qg = _get_col_stream_op(mesh_device, cfg.hidden_size, cfg.qkv_dim_per_chip + cfg.q_dim_per_chip, self.attn_dtype)
            if op_qg is not None:
                def _build_col_qg():
                    wqkv_gate = _pack_tp2_qkv_gate(
                        layer_state["self_attn.q_proj.weight"],
                        layer_state["self_attn.k_proj.weight"],
                        layer_state["self_attn.v_proj.weight"],
                        layer_state["self_attn.gate_proj.weight"],
                        tp=cfg.tp_size,
                    )
                    wqg_dev = _mesh_sharded(mesh_device, wqkv_gate, self.attn_dtype, shard_dim=-1)
                    try:
                        return op_qg.weight_from_device(wqg_dev)
                    finally:
                        wqg_dev.deallocate(True)
                self._col_wqkv_gate = (op_qg, _c("col_wqg", _build_col_qg))
            op_gu = _get_col_stream_op(mesh_device, cfg.hidden_size, 2 * (cfg.intermediate_size // cfg.tp_size), self.mlp_dtype)
            if op_gu is not None:
                def _build_col_gu():
                    gc = layer_state["mlp.gate_proj.weight"].transpose(-2, -1).chunk(cfg.tp_size, dim=-1)
                    uc = layer_state["mlp.up_proj.weight"].transpose(-2, -1).chunk(cfg.tp_size, dim=-1)
                    wgu_tp = torch.cat([torch.cat([gc[r], uc[r]], dim=-1) for r in range(cfg.tp_size)], dim=-1).unsqueeze(0).unsqueeze(0)
                    wgu_dev = _mesh_sharded(mesh_device, wgu_tp, self.mlp_dtype, shard_dim=-1)
                    try:
                        return op_gu.weight_from_device(wgu_dev)
                    finally:
                        wgu_dev.deallocate(True)
                self._col_gate_up = (op_gu, _c("col_wgu", _build_col_gu))

        self.attn_ck = tp2_compute_config(
            mesh_device, self.attn_dtype, fidelity_override=cfg.flags.prefill_fidelity
        )
        self.mlp_ck = tp2_compute_config(
            mesh_device, self.mlp_dtype, fidelity_override=cfg.flags.prefill_fidelity
        )
        self.sdpa_ck = tp2_sdpa_compute_config(mesh_device, lofi=cfg.flags.sdpa_prefill_lofi)

    def _linear(self, x, weight, ck, *, is_decode: bool, out_dtype=ttnn.bfloat16):
        m_dim = int(x.shape[2])
        if is_decode and m_dim <= 32:
            col_entry = self._col_weights.get(id(weight))
            if col_entry is not None:
                op, w_col = col_entry
                xm = x.memory_config()
                xl = (
                    x
                    if (xm.buffer_type == ttnn.BufferType.L1 and xm.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED)
                    else ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
                )
                try:
                    return op(xl, w_col, m_dim, out_memory_config=ttnn.L1_MEMORY_CONFIG)
                finally:
                    if xl is not x:
                        xl.deallocate(True)
        k_dim = int(weight.shape[-2])
        n_dim = int(weight.shape[-1])
        use_bf8_in = (not is_decode) and self.cfg.flags.prefill_bf8_act and m_dim >= 128
        inp = ttnn.typecast(x, ttnn.bfloat8_b) if (use_bf8_in and x.dtype != ttnn.bfloat8_b) else x
        try:
            if is_decode and m_dim == 32:
                pc = tp2_decode_1d_config(self.mesh_device, k_dim, n_dim)
            else:
                pc = tp2_prefill_2d_config(
                    self.mesh_device,
                    m_dim,
                    k_dim,
                    n_dim,
                    weight.dtype,
                    in0_dtype=inp.dtype,
                    out_dtype=out_dtype,
                    max_kblock=self.cfg.flags.prefill_kblock,
                )
            return ttnn.linear(
                inp,
                weight,
                dtype=out_dtype,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                program_config=pc,
                compute_kernel_config=ck,
            )
        finally:
            if inp is not x:
                inp.deallocate(True)

    def _rms_norm(self, x, weight, eps: float, *, weight_rm=None, is_decode: bool = False):
        if is_decode and self._decode_rn_mc is not None and weight_rm is not None and int(x.shape[2]) == 32:
            xs = ttnn.to_memory_config(x, self._decode_rn_mc)
            ys = ttnn.rms_norm(
                xs,
                weight=weight_rm,
                epsilon=eps,
                memory_config=self._decode_rn_mc,
                program_config=self._decode_rn_pc,
                compute_kernel_config=self.norm_ck,
            )
            xs.deallocate(True)
            out = ttnn.to_memory_config(ys, ttnn.L1_MEMORY_CONFIG)
            ys.deallocate(True)
            return out
        return ttnn.rms_norm(
            x,
            weight=weight,
            epsilon=eps,
            compute_kernel_config=self.norm_ck,
        )

    def _per_head_norm(self, x):
        # Unweighted per-head RMSNorm on [B, H, S, D] directly along last dim D
        out = ttnn.rms_norm(
            x,
            weight=None,
            epsilon=self.cfg.rms_norm_eps,
            compute_kernel_config=self.norm_ck,
        )
        x.deallocate(True)
        return out

    def _update_lightning_indexer(self, lightning_indexer, normed_x, *, n_real: int, total_tokens: int, chunk_start: int):
        """Route to the on-device indexer (no normed_x D2H) or the legacy CPU reference."""
        if getattr(lightning_indexer, "uses_device", False) or hasattr(lightning_indexer, "update_and_select_device"):
            return lightning_indexer.update_and_select_device(
                self.layer_idx,
                normed_x,
                total_tokens=total_tokens,
                chunk_start=chunk_start,
                n_real=n_real,
            )
        x_cpu = ttnn.to_torch(ttnn.get_device_tensors(normed_x)[0]).to(torch.bfloat16).reshape(-1, self.cfg.hidden_size)
        return lightning_indexer.update_and_select(
            self.layer_idx,
            x_cpu,
            total_tokens=total_tokens,
            chunk_start=chunk_start,
            n_real=n_real,
        )

    def forward_attention(
        self,
        normed_x,
        rope_cos_sin,
        *,
        is_decode: bool = False,
        kv_cache=None,
        page_table=None,
        chunk_start: int = 0,
        n_real_tokens: int | None = None,
        verify_kv: tuple | None = None,
        kv_out: dict | None = None,
        lightning_indexer=None,
        total_tokens: int = 0,
    ):
        rows = int(normed_x.shape[2])
        qkv_dim = self.cfg.qkv_dim_per_chip
        g_dim = self.cfg.q_dim_per_chip
        use_bf8_prefill = (not is_decode) and self.cfg.flags.prefill_bf8_act and rows >= 128

        if is_decode and rows <= 32 and self._col_wqkv_gate is not None:
            op_qg, wqg = self._col_wqkv_gate
            xm = normed_x.memory_config()
            xl = (
                normed_x
                if (xm.buffer_type == ttnn.BufferType.L1 and xm.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED)
                else ttnn.to_memory_config(normed_x, ttnn.L1_MEMORY_CONFIG)
            )
            try:
                qg = op_qg(xl, wqg, rows, out_memory_config=ttnn.L1_MEMORY_CONFIG)
            finally:
                if xl is not normed_x:
                    xl.deallocate(True)
            xqkv = ttnn.slice(qg, [0, 0, 0, 0], [1, 1, rows, qkv_dim], memory_config=ttnn.L1_MEMORY_CONFIG)
            gate = ttnn.slice(qg, [0, 0, 0, qkv_dim], [1, 1, rows, qkv_dim + g_dim], memory_config=ttnn.L1_MEMORY_CONFIG)
            qg.deallocate(True)
        else:
            # Cast normed_x to bf8 ONCE and share across wqkv + wgate (eliminates 2x prefill slice: -51.6 ms / 4k-52L)
            attn_in = (
                ttnn.typecast(normed_x, ttnn.bfloat8_b)
                if (use_bf8_prefill and normed_x.dtype != ttnn.bfloat8_b)
                else normed_x
            )
            try:
                xqkv = self._linear(attn_in, self.wqkv, self.attn_ck, is_decode=is_decode, out_dtype=ttnn.bfloat16)
                # Keep gate in bfloat16: TTNN binary_ng silently corrupts input_tensor_b_activations=[SIGMOID]
                # on bfloat8_b input (PCC=0.849 vs 0.999964 for bf16 * sig(bf16) -> bf8).
                gate = self._linear(
                    attn_in,
                    self.wgate,
                    self.attn_ck,
                    is_decode=is_decode,
                    out_dtype=ttnn.bfloat16,
                )
            finally:
                if attn_in is not normed_x:
                    attn_in.deallocate(True)

        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            xqkv,
            num_heads=self.cfg.q_heads_per_chip,
            num_kv_heads=self.cfg.kv_heads_per_chip,
            transpose_k_heads=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        xqkv.deallocate(True)

        q = self._per_head_norm(q)
        k = self._per_head_norm(k)

        if self.uses_rope and rope_cos_sin is not None:
            cos, sin = rope_cos_sin
            rope_hf = getattr(ttnn.experimental, "rotary_embedding_hf", None)
            if rope_hf is not None:
                q_r = rope_hf(q, cos, sin, is_decode_mode=False, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                k_r = rope_hf(k, cos, sin, is_decode_mode=False, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            else:
                q_r = ttnn.experimental.rotary_embedding(q, cos, sin, None)
                k_r = ttnn.experimental.rotary_embedding(k, cos, sin, None)
            q.deallocate(True)
            k.deallocate(True)
            q, k = q_r, k_r

        # Populate paged KV cache when a MuseTP2KVCache object is supplied
        layer_kv_pair = None
        kv_owned_by_cache = False
        if kv_cache is not None:
            if hasattr(kv_cache, "write_prefill_kv"):
                kv_owned_by_cache = bool(
                    kv_cache.write_prefill_kv(
                        self.layer_idx, k, v, start_pos=chunk_start, n_tokens=n_real_tokens
                    )
                )
                layer_kv_pair = kv_cache.caches[self.layer_idx]
            else:
                layer_kv_pair = kv_cache

        # Prefill / contiguous SDPA (paged chunked SDPA when kv_cache + chunk_start > 0;
        # causal masked speculative verify when verify_kv=(k_hist, v_hist, attn_mask) is supplied)
        if verify_kv is not None:
            k_hist, v_hist, attn_mask = verify_kv
            k_full = ttnn.concat([k_hist, k], dim=2)
            v_full = ttnn.concat([v_hist, v], dim=2)
            k_len = int(k_full.shape[2])
            sdpa_pc = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=self.mesh_device.compute_with_storage_grid_size(),
                q_chunk_size=32,
                k_chunk_size=max(64, min(128, ((k_len + 63) // 64) * 64)),
                exp_approx_mode=False,
            )
            attn_out = ttnn.transformer.scaled_dot_product_attention(
                q,
                k_full,
                v_full,
                attn_mask=attn_mask,
                is_causal=False,
                scale=self.cfg.attention_scale,
                program_config=sdpa_pc,
                compute_kernel_config=self.sdpa_ck,
            )
            k_full.deallocate(True)
            v_full.deallocate(True)
        elif (
            self.is_sliding
            and kv_cache is not None
            and hasattr(kv_cache, "swa_prev_kv")
            and chunk_start > 0
            and self.layer_idx in kv_cache.swa_prev_kv
        ):
            # Multi-chunk SWA-2048 prefill (two-chunk contiguous [k_prev, k_cur]).
            # MUSE_TP2_SWA_EXACT_MODE selects the kernel:
            #   msa128       legacy sparse_sdpa_msa(block_size=128) -- block-granular left
            #                edge leaks up to 127 expired tokens (kept as default until probed);
            #   chunked_sdpa native scaled_dot_product_attention(is_causal=True,
            #                sliding_window_size=2048) -- exact token-level SWA, no ROW_MAJOR.
            k_prev, v_prev = kv_cache.swa_prev_kv.pop(self.layer_idx)
            k_cur_bf8 = ttnn.typecast(k, ttnn.bfloat8_b) if k.dtype != ttnn.bfloat8_b else ttnn.clone(k)
            v_cur_bf8 = ttnn.typecast(v, ttnn.bfloat8_b) if v.dtype != ttnn.bfloat8_b else ttnn.clone(v)
            prev_len = int(k_prev.shape[2])
            kv_cache.swa_prev_kv[self.layer_idx] = (k_cur_bf8, v_cur_bf8)
            try:
                if self.cfg.flags.swa_exact_mode == "chunked_sdpa":
                    total_len = prev_len + rows
                    q_chunk = 256 if total_len % 256 == 0 else 128
                    k_chunk = max(self.cfg.flags.min_k_chunk, 256 if total_len % 256 == 0 else 128)
                    sdpa_pc = build_sliding_sdpa_program_config(
                        self.mesh_device,
                        total_len,
                        q_chunk_size=q_chunk,
                        k_chunk_size=k_chunk,
                    )
                    attn_out = sliding_sdpa_attention(
                        q,
                        k_prev,
                        v_prev,
                        k_cur_bf8,
                        v_cur_bf8,
                        prev_len=prev_len,
                        window=self.cfg.sliding_window,
                        scale=self.cfg.attention_scale,
                        program_config=sdpa_pc,
                        compute_kernel_config=self.sdpa_ck,
                    )
                else:
                    idx_tt = kv_cache.get_swa_msa_indices(
                        rows, prev_len=prev_len, window=self.cfg.sliding_window, block_size=128
                    )
                    attn_out = msa128_attention(
                        q,
                        k_prev,
                        v_prev,
                        k_cur_bf8,
                        v_cur_bf8,
                        idx_tt,
                        scale=self.cfg.attention_scale,
                        prev_len=prev_len,
                        block_size=128,
                        compute_kernel_config=self.sdpa_ck,
                    )
            finally:
                k_prev.deallocate(True)
                v_prev.deallocate(True)
        elif layer_kv_pair is not None and page_table is not None and chunk_start > 0:
            eff_page_table = page_table
            eff_chunk_start = int(chunk_start)
            sparse_pt = None
            if (
                not self.is_sliding
                and lightning_indexer is not None
                and total_tokens > lightning_indexer.min_ctx
            ):
                n_real = n_real_tokens if n_real_tokens is not None else rows
                blocks = self._update_lightning_indexer(
                    lightning_indexer,
                    normed_x,
                    n_real=n_real,
                    total_tokens=total_tokens,
                    chunk_start=chunk_start,
                )
                if blocks is not None:
                    num_cur_blks = (n_real + 63) // 64
                    eff_chunk_start = (len(blocks) - num_cur_blks) * 64
                    sparse_pt = ttnn.from_torch(
                        torch.tensor(blocks, dtype=torch.int32).reshape(1, len(blocks)),
                        device=self.mesh_device,
                        dtype=ttnn.int32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
                    )
                    eff_page_table = sparse_pt
            k_chunk = max(self.cfg.flags.min_k_chunk, 256)
            q_chunk = min(256, max(64, rows))
            sdpa_pc = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=self.mesh_device.compute_with_storage_grid_size(),
                q_chunk_size=q_chunk,
                k_chunk_size=k_chunk,
                exp_approx_mode=True,
            )
            # Pre-scale Q by qk_scale_factor so chunked SDPA uses its built-in 1/sqrt(head_dim) scale
            # (matches vLLM MuseGlimmerAttention and avoids TTNN chunked SDPA scale= kwarg nanobind bug)
            q_scaled = ttnn.mul(q, self.cfg.qk_scale_factor)
            try:
                attn_out = ttnn.transformer.chunked_scaled_dot_product_attention(
                    q_scaled,
                    layer_kv_pair[0],
                    layer_kv_pair[1],
                    eff_page_table,
                    eff_chunk_start,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    program_config=sdpa_pc,
                    compute_kernel_config=self.sdpa_ck,
                )
            finally:
                q_scaled.deallocate(True)
                if sparse_pt is not None:
                    sparse_pt.deallocate(True)
        else:
            if (
                not self.is_sliding
                and lightning_indexer is not None
                and total_tokens > lightning_indexer.min_ctx
            ):
                n_real = n_real_tokens if n_real_tokens is not None else rows
                self._update_lightning_indexer(
                    lightning_indexer,
                    normed_x,
                    n_real=n_real,
                    total_tokens=total_tokens,
                    chunk_start=chunk_start,
                )
            if self.is_sliding and kv_cache is not None and hasattr(kv_cache, "swa_prev_kv"):
                old = kv_cache.swa_prev_kv.pop(self.layer_idx, None)
                if old is not None:
                    old[0].deallocate(True)
                    old[1].deallocate(True)
                k_save = ttnn.typecast(k, ttnn.bfloat8_b) if k.dtype != ttnn.bfloat8_b else ttnn.clone(k)
                v_save = ttnn.typecast(v, ttnn.bfloat8_b) if v.dtype != ttnn.bfloat8_b else ttnn.clone(v)
                kv_cache.swa_prev_kv[self.layer_idx] = (k_save, v_save)
            sdpa_kwargs = {
                "is_causal": True,
                "scale": self.cfg.attention_scale,
                "compute_kernel_config": self.sdpa_ck,
            }
            if self.is_sliding and rows > self.cfg.sliding_window:
                sdpa_kwargs["sliding_window_size"] = self.cfg.sliding_window
            if rows >= 64:
                sdpa_kwargs["program_config"] = ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=self.mesh_device.compute_with_storage_grid_size(),
                    q_chunk_size=min(256, max(64, rows)),
                    k_chunk_size=max(self.cfg.flags.min_k_chunk, min(256, rows)),
                    exp_approx_mode=True,
                )
            attn_out = ttnn.transformer.scaled_dot_product_attention(q, k, v, **sdpa_kwargs)

        q.deallocate(True)
        if kv_out is not None:
            kv_out[self.layer_idx] = (k, v)
        elif not kv_owned_by_cache:
            k.deallocate(True)
            v.deallocate(True)

        concat = ttnn.experimental.nlp_concat_heads(
            attn_out, memory_config=ttnn.L1_MEMORY_CONFIG if is_decode else ttnn.DRAM_MEMORY_CONFIG
        )
        attn_out.deallocate(True)

        gated = ttnn.multiply(
            concat,
            gate,
            input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID],
            dtype=ttnn.bfloat8_b if use_bf8_prefill else None,
            memory_config=ttnn.L1_MEMORY_CONFIG if is_decode else ttnn.DRAM_MEMORY_CONFIG,
        )
        concat.deallocate(True)
        gate.deallocate(True)

        # Direct bf8 output -> bf8 AllReduce -> post_attn_ln(bf8) skips both AR typecasts (-17 ms / 4k-52L)
        o_out_dtype = ttnn.bfloat8_b if use_bf8_prefill else ttnn.bfloat16
        o_local = self._linear(gated, self.o_proj, self.attn_ck, is_decode=is_decode, out_dtype=o_out_dtype)
        gated.deallocate(True)

        o_global = tp2_all_reduce(
            self.mesh_device,
            o_local,
            bf8_payload=self.cfg.flags.ar_bf8 if is_decode else (True if use_bf8_prefill else self.cfg.flags.ar_bf8_prefill),
            keep_bf8=use_bf8_prefill,
            memory_config=ttnn.L1_MEMORY_CONFIG if is_decode else ttnn.DRAM_MEMORY_CONFIG,
        )
        o_local.deallocate(True)
        return o_global

    def forward_mlp(self, normed_x, *, is_decode: bool = False):
        m_dim = int(normed_x.shape[2])
        # Fast L1-resident fused gate_up column_stream decode path (-0.55 ms / 52L vs separate)
        if (
            is_decode
            and m_dim <= 32
            and self._col_gate_up is not None
            and id(self.down_proj) in self._col_weights
        ):
            op_gu, wgu = self._col_gate_up
            op_d, wd = self._col_weights[id(self.down_proj)]
            inter_half = self.cfg.intermediate_size // self.cfg.tp_size
            xm = normed_x.memory_config()
            xl = (
                normed_x
                if (xm.buffer_type == ttnn.BufferType.L1 and xm.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED)
                else ttnn.to_memory_config(normed_x, ttnn.L1_MEMORY_CONFIG)
            )
            try:
                gu = op_gu(xl, wgu, m_dim, out_memory_config=ttnn.L1_MEMORY_CONFIG)
            finally:
                if xl is not normed_x:
                    xl.deallocate(True)
            gate = ttnn.slice(gu, [0, 0, 0, 0], [1, 1, m_dim, inter_half], memory_config=ttnn.L1_MEMORY_CONFIG)
            up = ttnn.slice(gu, [0, 0, 0, inter_half], [1, 1, m_dim, 2 * inter_half], memory_config=ttnn.L1_MEMORY_CONFIG)
            gu.deallocate(True)
            inter = ttnn.multiply(
                gate, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=ttnn.L1_MEMORY_CONFIG
            )
            gate.deallocate(True)
            up.deallocate(True)
            down_local = op_d(inter, wd, m_dim, out_memory_config=ttnn.L1_MEMORY_CONFIG)
            inter.deallocate(True)
            down_global = tp2_all_reduce(
                self.mesh_device,
                down_local,
                bf8_payload=self.cfg.flags.ar_bf8,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            down_local.deallocate(True)
            return down_global

        use_bf8_in = (not is_decode) and self.cfg.flags.prefill_bf8_act and m_dim >= 128
        inter_dtype = ttnn.bfloat8_b if (not is_decode and self.cfg.flags.prefill_bf8_act) else ttnn.bfloat16
        # Cast normed_x to bfloat8_b ONCE and share across gate_proj + up_proj (saves 0.114 ms/layer)
        mlp_in = ttnn.typecast(normed_x, ttnn.bfloat8_b) if (use_bf8_in and normed_x.dtype != ttnn.bfloat8_b) else normed_x
        try:
            gate = self._linear(mlp_in, self.gate_proj, self.mlp_ck, is_decode=is_decode, out_dtype=inter_dtype)
            up = self._linear(mlp_in, self.up_proj, self.mlp_ck, is_decode=is_decode, out_dtype=inter_dtype)
        finally:
            if mlp_in is not normed_x:
                mlp_in.deallocate(True)
        inter = ttnn.multiply(
            gate, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], dtype=inter_dtype
        )
        gate.deallocate(True)
        up.deallocate(True)

        down_out_dtype = ttnn.bfloat8_b if use_bf8_in else ttnn.bfloat16
        down_local = self._linear(inter, self.down_proj, self.mlp_ck, is_decode=is_decode, out_dtype=down_out_dtype)
        inter.deallocate(True)

        down_global = tp2_all_reduce(
            self.mesh_device,
            down_local,
            bf8_payload=self.cfg.flags.ar_bf8 if is_decode else (True if use_bf8_in else self.cfg.flags.ar_bf8_prefill),
            keep_bf8=use_bf8_in,
        )
        down_local.deallocate(True)
        return down_global

    def __call__(
        self,
        hidden_states,
        rope_cos_sin=None,
        *,
        is_decode: bool = False,
        kv_cache=None,
        page_table=None,
        chunk_start: int = 0,
        n_real_tokens: int | None = None,
        verify_kv: tuple | None = None,
        kv_out: dict | None = None,
        lightning_indexer=None,
        total_tokens: int = 0,
    ):
        residual = hidden_states
        normed = self._rms_norm(
            hidden_states, self.input_ln_w, self.cfg.rms_norm_eps, weight_rm=self.input_ln_w_rm, is_decode=is_decode
        )
        attn = self.forward_attention(
            normed,
            rope_cos_sin,
            is_decode=is_decode,
            kv_cache=kv_cache,
            page_table=page_table,
            chunk_start=chunk_start,
            n_real_tokens=n_real_tokens,
            verify_kv=verify_kv,
            kv_out=kv_out,
            lightning_indexer=lightning_indexer,
            total_tokens=total_tokens,
        )
        normed.deallocate(True)
        attn_post = self._rms_norm(
            attn, self.post_attn_ln_w, self.cfg.post_norm_eps, weight_rm=self.post_attn_ln_w_rm, is_decode=is_decode
        )
        attn.deallocate(True)
        h_mid = ttnn.add(
            residual,
            attn_post,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.L1_MEMORY_CONFIG if is_decode else ttnn.DRAM_MEMORY_CONFIG,
        )
        attn_post.deallocate(True)

        normed_ffn = self._rms_norm(
            h_mid, self.pre_ffn_ln_w, self.cfg.rms_norm_eps, weight_rm=self.pre_ffn_ln_w_rm, is_decode=is_decode
        )
        ffn = self.forward_mlp(normed_ffn, is_decode=is_decode)
        normed_ffn.deallocate(True)
        ffn_post = self._rms_norm(
            ffn, self.post_ffn_ln_w, self.cfg.post_norm_eps, weight_rm=self.post_ffn_ln_w_rm, is_decode=is_decode
        )
        ffn.deallocate(True)
        h_out = ttnn.add(
            h_mid,
            ffn_post,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.L1_MEMORY_CONFIG if is_decode else ttnn.DRAM_MEMORY_CONFIG,
        )
        h_mid.deallocate(True)
        ffn_post.deallocate(True)
        return h_out
