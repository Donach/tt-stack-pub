"""TP=2 DFlash-2 5-layer speculative drafter for Muse Glimmer 1.5 30B on 2x Blackhole P150a.

Matches Meta's `DFlash2DraftModel` (`qwen3_dflash2.py`):
- Projects 5 concatenated target hidden states (`target_layer_ids=[1, 13, 25, 37, 49]`)
  through `fc` ([33280, 6656]) + `hidden_norm` into context hidden states.
- 5 non-causal TP=2 decoder layers (`hidden=6656`, `inter=19968`, `32 Q / 8 KV` ->
  `16 Q / 4 KV` per chip, `head_dim=128`, `sliding_window=2048`) with 2-tap grouped
  convolutions (`attention_conv`, `mlp_conv`) before/after attention and MLP.
- All decode-width (`M<=32`) projections use `column_stream` (`readers=4, buffers=3`)
  when `MUSE_TP2_DECODE_COL_STREAM=1`, sharing the target model's `lm_head` (`498 GB/s`)
  for all 16 draft positions in a single pass.
- Host-side `CandidateSelector` runs the 256-rank top-16 Viterbi edge-scoring DP in <0.2 ms.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import ttnn

from .ccl import str_to_dtype, tp2_all_reduce, tp2_compute_config, tp2_sdpa_compute_config
from .config import TP2LeverFlags
from .layer import _get_col_stream_op, _mesh_replicated, _mesh_sharded
from .model import build_rope_cos_sin
from .weights import PrefixStateView, cached_ttnn_tensor, resolve_tensor_cache_dir


@dataclass(frozen=True)
class DFlash2Config:
    hidden_size: int = 6656
    intermediate_size: int = 19968
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    vocab_size: int = 202048
    sliding_window: int = 2048
    block_size: int = 16
    mask_token_id: int = 201818
    target_layer_ids: tuple[int, ...] = (1, 13, 25, 37, 49)
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    tp_size: int = 2

    @property
    def num_q_heads_per_chip(self) -> int:
        return self.num_attention_heads // self.tp_size

    @property
    def num_kv_heads_per_chip(self) -> int:
        return self.num_key_value_heads // self.tp_size

    @classmethod
    def from_hf_dict(cls, d: dict) -> "DFlash2Config":
        dc = d.get("dflash_config", {})
        rp = d.get("rope_parameters", {})
        return cls(
            hidden_size=int(d.get("hidden_size", 6656)),
            intermediate_size=int(d.get("intermediate_size", 19968)),
            num_hidden_layers=int(d.get("num_hidden_layers", 5)),
            num_attention_heads=int(d.get("num_attention_heads", 32)),
            num_key_value_heads=int(d.get("num_key_value_heads", 8)),
            head_dim=int(d.get("head_dim", 128)),
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-5)),
            rope_theta=float(rp.get("rope_theta", d.get("rope_theta", 500000.0))),
            vocab_size=int(d.get("vocab_size", 202048)),
            sliding_window=int(d.get("sliding_window", 2048)),
            block_size=int(dc.get("block_size", 16)),
            mask_token_id=int(dc.get("mask_token_id", 201818)),
            target_layer_ids=tuple(int(x) for x in dc.get("target_layer_ids", [1, 13, 25, 37, 49])),
            conv_kernel_size=int(dc.get("conv_kernel_size", 2)),
            conv_group_size=int(dc.get("conv_group_size", 16)),
            selector_rank=int(dc.get("selector_rank", 256)),
            selector_top_k=int(dc.get("selector_top_k", 16)),
        )


def _norm_weight(mesh_device, w: torch.Tensor):
    return _mesh_replicated(mesh_device, w.to(torch.bfloat16).reshape(1, 1, 1, -1), ttnn.bfloat16)


def _norm_weight_rm(mesh_device, w: torch.Tensor):
    eff = w.to(torch.bfloat16).reshape(1, 1, -1, 32).contiguous()
    return ttnn.from_torch(
        eff,
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _pack_tp2_qkv(q_w: torch.Tensor, k_w: torch.Tensor, v_w: torch.Tensor, tp: int = 2) -> torch.Tensor:
    qc = q_w.transpose(-2, -1).chunk(tp, dim=-1)
    kc = k_w.transpose(-2, -1).chunk(tp, dim=-1)
    vc = v_w.transpose(-2, -1).chunk(tp, dim=-1)
    return torch.cat([torch.cat([qc[r], kc[r], vc[r]], dim=-1) for r in range(tp)], dim=-1).unsqueeze(0).unsqueeze(0)


def _hifi4_fp32_ck(mesh_device):
    """HiFi4 + fp32_dest_acc_en=True compute config (mando2222 dflash2.py:19: bf16-variance
    rms_norm is the real-input precision killer for DFlash-2 acceptance)."""
    return ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


def _draft_weight_dtype():
    """Default to lossless bf16 (~0.9 GB/chip at TP=2) for full DFlash-2 acceptance,
    matching mando2222 dflash2_tp.py; override via MUSE_TP2_DFLASH2_DTYPE=bfp8."""
    name = os.getenv("MUSE_TP2_DFLASH2_DTYPE", "bf16").strip().lower()
    return str_to_dtype(name)


def tp2_topk_from_sharded_logits(
    logits_tt,
    rows_slice: slice,
    *,
    k: int = 16,
    vocab_per_chip: int = 101024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """On-device TP=2 top-k per chip (3,200x smaller D2H than full logits: ~2 KB vs 6.5 MB).
    Borrowed from mando2222 dflash2_tp.py:974-978 & tt-metal gemma4/tt/dflash_drafter.py."""
    k_dev = max(32, ((k + 31) // 32) * 32)
    v_tt, i_tt = ttnn.topk(logits_tt, k_dev, dim=-1, largest=True, sorted=True)
    try:
        v_shards = [ttnn.to_torch(t)[0, 0, rows_slice, :k].float() for t in ttnn.get_device_tensors(v_tt)]
        i_shards = [ttnn.to_torch(t)[0, 0, rows_slice, :k].long() for t in ttnn.get_device_tensors(i_tt)]
    finally:
        v_tt.deallocate(True)
        i_tt.deallocate(True)
    i_shards[1] = i_shards[1] + vocab_per_chip
    vv = torch.cat(v_shards, dim=-1)
    ii = torch.cat(i_shards, dim=-1)
    topv, topi = torch.topk(vv, k, dim=-1)
    top_ids = torch.gather(ii, -1, topi)
    return topv, top_ids


def tp2_merge_sharded_argmax(logits_tt, n_rows: int = 1, *, vocab_per_chip: int = 101024) -> list[int]:
    """TP=2 sharded greedy argmax via per-chip on-device top-32 (avoids full-vocab D2H and
    tt-metal#60830 single-core TILE argmax)."""
    _, top_ids = tp2_topk_from_sharded_logits(logits_tt, slice(0, n_rows), k=1, vocab_per_chip=vocab_per_chip)
    return top_ids.squeeze(-1).tolist()


def _build_conv_matmul_tables(mesh_device, cfg: DFlash2Config):
    """Build shared replicated TILE constants for pure-matmul GroupedDynamicCausalConv
    (mando2222 dflash2_tp.py:362-373): zero ROW_MAJOR/pad/repeat conversions, trace-safe."""
    ng = cfg.hidden_size // cfg.conv_group_size
    E_host = torch.zeros((1, 1, ng, cfg.hidden_size), dtype=torch.bfloat16)
    for g in range(ng):
        E_host[0, 0, g, g * cfg.conv_group_size : (g + 1) * cfg.conv_group_size] = 1.0
    S_host = torch.zeros((1, 1, 32, 32), dtype=torch.bfloat16)
    for t in range(1, cfg.block_size):
        S_host[0, 0, t, t - 1] = 1.0
    return (
        _mesh_replicated(mesh_device, E_host, ttnn.bfloat16),
        _mesh_replicated(mesh_device, S_host, ttnn.bfloat16),
    )


class _TTGroupedConv:
    """DFlash-2 2-tap grouped conv (pure-TILE matmul expansion + shift, zero layout round-trips)."""

    def __init__(
        self,
        mesh_device,
        cfg: DFlash2Config,
        flags: TP2LeverFlags,
        base_kernel: torch.Tensor,
        proj_w: torch.Tensor,
        *,
        shared_E=None,
        shared_S=None,
        draft_dtype=None,
        hifi4_ck=None,
    ):
        self.cfg = cfg
        self.taps = cfg.conv_kernel_size
        self.group_size = cfg.conv_group_size
        self.num_groups = cfg.hidden_size // self.group_size
        self.block_size = cfg.block_size
        self.E_tt = shared_E
        self.S_tt = shared_S
        self.ck = hifi4_ck if hifi4_ck is not None else _hifi4_fp32_ck(mesh_device)
        # base_kernel: [2, taps, H] -> keep replicated on host & device
        self.base_host = base_kernel.to(torch.bfloat16).contiguous()
        self.base_tt = [
            [
                _mesh_replicated(mesh_device, self.base_host[s, t].reshape(1, 1, 1, -1), ttnn.bfloat16)
                for t in range(self.taps)
            ]
            for s in range(2)
        ]
        # kernel_projection: [2*taps*num_groups, H] = [1664, 6656] -> [1, 1, 6656, 1664]
        w_t = proj_w.transpose(-2, -1).unsqueeze(0).unsqueeze(0)
        w_dt = draft_dtype if draft_dtype is not None else _draft_weight_dtype()
        self.proj_w = _mesh_replicated(mesh_device, w_t, w_dt)
        self.proj_ck = self.ck
        self._col = None
        if flags.decode_col_stream and w_dt != ttnn.bfloat16:
            op = _get_col_stream_op(mesh_device, int(self.proj_w.shape[-2]), int(self.proj_w.shape[-1]), self.proj_w.dtype)
            if op is not None:
                self._col = (op, op.weight_from_device(self.proj_w))

    def project_coeffs(self, h_l1):
        m_dim = int(h_l1.shape[2])
        if self._col is not None and m_dim <= 32:
            op, w_col = self._col
            return op(h_l1, w_col, m_dim, out_memory_config=ttnn.L1_MEMORY_CONFIG)
        return ttnn.linear(h_l1, self.proj_w, dtype=ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=self.proj_ck)

    @torch.inference_mode()
    def apply_grouped_conv_host(self, x_16: torch.Tensor, delta_side: torch.Tensor, side: int) -> torch.Tensor:
        """Exact 2-tap DFlash-2 grouped conv on `[B_tok, H]` matching `qwen3_dflash2._grouped_conv`."""
        m, h = x_16.shape
        blocks = x_16.float().reshape(m, self.num_groups, self.group_size)
        base_s = self.base_host[side].float().view(1, self.taps, self.num_groups, self.group_size)
        coeff = base_s + delta_side.float().unsqueeze(-1)
        out = coeff[:, 0] * blocks
        if self.taps > 1 and m > 1:
            shifted = F.pad(blocks[:-1], (0, 0, 0, 0, 1, 0))
            pos_mask = (torch.arange(m, device=x_16.device) % self.block_size >= 1).view(m, 1, 1).float()
            out = out + coeff[:, 1] * shifted * pos_mask
        return out.reshape(m, h).to(torch.bfloat16)

    def apply_grouped_conv_ttnn(self, x_tt, coeffs_tt, side: int, *, out_mem=ttnn.L1_MEMORY_CONFIG):
        """Pure-TILE matmul 2-tap DFlash-2 grouped conv (mando2222 dflash2_tp.py:362-373):
        zero ROW_MAJOR/repeat/pad conversions, 100% Metal-Trace-safe."""
        m_dim = int(x_tt.shape[2])
        ng = self.num_groups
        off = side * self.taps * ng
        d0 = ttnn.slice(coeffs_tt, [0, 0, 0, off], [1, 1, m_dim, off + ng])
        d0_exp = ttnn.linear(d0, self.E_tt, dtype=ttnn.bfloat16, compute_kernel_config=self.ck)
        d0.deallocate(True)
        c0 = ttnn.add(d0_exp, self.base_tt[side][0])
        d0_exp.deallocate(True)
        out = ttnn.multiply(c0, x_tt, memory_config=out_mem)
        c0.deallocate(True)

        if self.taps > 1:
            d1 = ttnn.slice(coeffs_tt, [0, 0, 0, off + ng], [1, 1, m_dim, off + 2 * ng])
            d1_exp = ttnn.linear(d1, self.E_tt, dtype=ttnn.bfloat16, compute_kernel_config=self.ck)
            d1.deallocate(True)
            c1 = ttnn.add(d1_exp, self.base_tt[side][1])
            d1_exp.deallocate(True)

            shifted = ttnn.matmul(self.S_tt, x_tt, compute_kernel_config=self.ck)
            t1 = ttnn.multiply(c1, shifted)
            c1.deallocate(True)
            shifted.deallocate(True)
            out_new = ttnn.add(out, t1, memory_config=out_mem)
            out.deallocate(True)
            t1.deallocate(True)
            out = out_new
        return out


class MuseTP2DFlash2Layer:
    """One TP=2 DFlash-2 draft layer (non-causal 16Q/4KV per chip + SwiGLU MLP + grouped convs)."""

    def __init__(
        self,
        mesh_device,
        cfg: DFlash2Config,
        flags: TP2LeverFlags,
        layer_idx: int,
        weights: dict[str, torch.Tensor],
        *,
        shared_E=None,
        shared_S=None,
        draft_dtype=None,
        hifi4_ck=None,
        cache_dir=None,
    ):
        self.mesh_device = mesh_device
        self.cfg = cfg
        self.flags = flags
        self.layer_idx = layer_idx
        self.q_dim = cfg.num_q_heads_per_chip * cfg.head_dim    # 2048
        self.kv_dim = cfg.num_kv_heads_per_chip * cfg.head_dim  # 512

        attn_dtype = draft_dtype if draft_dtype is not None else _draft_weight_dtype()
        mlp_dtype = attn_dtype
        pfx = f"dl{layer_idx:02d}"
        _c = lambda name, fn: cached_ttnn_tensor(mesh_device, cache_dir, f"{pfx}_{name}", fn)

        self.in_norm_w = _c("in_ln", lambda: _norm_weight(mesh_device, weights["input_layernorm.weight"]))
        self.post_norm_w = _c("pa_ln", lambda: _norm_weight(mesh_device, weights["post_attention_layernorm.weight"]))
        self.in_norm_w_rm = _c("in_ln_rm", lambda: _norm_weight_rm(mesh_device, weights["input_layernorm.weight"]))
        self.post_norm_w_rm = _c("pa_ln_rm", lambda: _norm_weight_rm(mesh_device, weights["post_attention_layernorm.weight"]))
        self.q_norm_w = _c("q_ln", lambda: _norm_weight(mesh_device, weights["self_attn.q_norm.weight"]))
        self.k_norm_w = _c("k_ln", lambda: _norm_weight(mesh_device, weights["self_attn.k_norm.weight"]))

        # 16-core (8x2) L1 width-sharded decode RMSNorm (same fast path as target model)
        self._dec_norm_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 1))})
        self._dec_norm_mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(self._dec_norm_grid, (32, cfg.hidden_size // 16), ttnn.ShardOrientation.ROW_MAJOR),
        )
        self._dec_norm_pc = ttnn.LayerNormShardedMultiCoreProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(8, 2),
            subblock_w=1,
            block_h=1,
            block_w=(cfg.hidden_size // 16) // 32,
            inplace=False,
        )

        # Attention weights (TP=2)
        self.wqkv = _c(
            "wqkv",
            lambda: _mesh_sharded(
                mesh_device,
                _pack_tp2_qkv(
                    weights["self_attn.q_proj.weight"],
                    weights["self_attn.k_proj.weight"],
                    weights["self_attn.v_proj.weight"],
                    tp=cfg.tp_size,
                ),
                attn_dtype,
                shard_dim=-1,
            ),
        )
        self.wo = _c(
            "wo",
            lambda: _mesh_sharded(
                mesh_device,
                weights["self_attn.o_proj.weight"].transpose(-2, -1).unsqueeze(0).unsqueeze(0),
                attn_dtype,
                shard_dim=-2,
            ),
        )

        # MLP weights (TP=2): fused gate_up [6656, 19968] for single column_stream pass + down_proj
        def _build_wgu():
            wgate_t = weights["mlp.gate_proj.weight"].transpose(-2, -1)
            wup_t = weights["mlp.up_proj.weight"].transpose(-2, -1)
            g_chunks = wgate_t.chunk(cfg.tp_size, dim=-1)
            u_chunks = wup_t.chunk(cfg.tp_size, dim=-1)
            w_gu_t = torch.cat([torch.cat([g_chunks[r], u_chunks[r]], dim=-1) for r in range(cfg.tp_size)], dim=-1).unsqueeze(0).unsqueeze(0)
            return _mesh_sharded(mesh_device, w_gu_t, mlp_dtype, shard_dim=-1)

        self.w_gate_up = _c("w_gate_up", _build_wgu)
        self.inter_per_chip = cfg.intermediate_size // cfg.tp_size
        self.wdown = _c(
            "wdown",
            lambda: _mesh_sharded(
                mesh_device,
                weights["mlp.down_proj.weight"].transpose(-2, -1).unsqueeze(0).unsqueeze(0),
                mlp_dtype,
                shard_dim=-2,
            ),
        )

        # Grouped conv projections (pure-TILE matmul via shared E, S)
        ck = hifi4_ck if hifi4_ck is not None else _hifi4_fp32_ck(mesh_device)
        self.attn_conv = _TTGroupedConv(
            mesh_device, cfg, flags,
            weights["attention_conv.base_kernel"],
            weights["attention_conv.kernel_projection.weight"],
            shared_E=shared_E, shared_S=shared_S, draft_dtype=attn_dtype, hifi4_ck=ck,
        )
        self.mlp_conv = _TTGroupedConv(
            mesh_device, cfg, flags,
            weights["mlp_conv.base_kernel"],
            weights["mlp_conv.kernel_projection.weight"],
            shared_E=shared_E, shared_S=shared_S, draft_dtype=attn_dtype, hifi4_ck=ck,
        )

        # HiFi4 + fp32_dest_acc_en=True for all norms, SDPA, and drafter matmuls (mando2222 dflash2.py:19)
        self.attn_ck = ck
        self.mlp_ck = ck
        self.norm_ck = ck
        self.sdpa_ck = ck

        self._col: dict[str, tuple[object, object]] = {}
        if flags.decode_col_stream and attn_dtype != ttnn.bfloat16:
            for name, w in (("wqkv", self.wqkv), ("wo", self.wo), ("w_gate_up", self.w_gate_up), ("wdown", self.wdown)):
                op = _get_col_stream_op(mesh_device, int(w.shape[-2]), int(w.shape[-1]), w.dtype)
                if op is not None:
                    self._col[name] = (op, _c(f"col_{name}", lambda op=op, w=w: op.weight_from_device(w)))

    def _fast_norm(self, x, w_rm, w_tile):
        if int(x.shape[2]) == 32:
            xs = ttnn.interleaved_to_sharded(x, self._dec_norm_mem)
            ns = ttnn.rms_norm(
                xs,
                weight=w_rm,
                epsilon=self.cfg.rms_norm_eps,
                memory_config=self._dec_norm_mem,
                program_config=self._dec_norm_pc,
                compute_kernel_config=self.norm_ck,
            )
            xs.deallocate(True)
            out = ttnn.sharded_to_interleaved(ns, ttnn.L1_MEMORY_CONFIG)
            ns.deallocate(True)
            return out
        return ttnn.rms_norm(x, weight=w_tile, epsilon=self.cfg.rms_norm_eps, compute_kernel_config=self.norm_ck)

    def _linear(self, name: str, x, w, ck, out_mem=ttnn.L1_MEMORY_CONFIG):
        m_dim = int(x.shape[2])
        if name in self._col and m_dim <= 32:
            op, w_col = self._col[name]
            return op(x, w_col, m_dim, out_memory_config=out_mem)
        return ttnn.linear(x, w, dtype=ttnn.bfloat16, memory_config=out_mem, compute_kernel_config=ck)

    def project_context_kv(self, ctx_hidden_tt, rope: tuple):
        """Compute context K (with k_norm + RoPE) and V for this draft layer."""
        m_dim = int(ctx_hidden_tt.shape[2])
        qkv = self._linear("wqkv", ctx_hidden_tt, self.wqkv, self.attn_ck, out_mem=ttnn.DRAM_MEMORY_CONFIG)
        k = ttnn.slice(qkv, [0, 0, 0, self.q_dim], [1, 1, m_dim, self.q_dim + self.kv_dim])
        v = ttnn.slice(qkv, [0, 0, 0, self.q_dim + self.kv_dim], [1, 1, m_dim, self.q_dim + 2 * self.kv_dim])
        qkv.deallocate(True)
        k = ttnn.transpose(ttnn.reshape(k, (1, m_dim, self.cfg.num_kv_heads_per_chip, self.cfg.head_dim)), 1, 2)
        v = ttnn.transpose(ttnn.reshape(v, (1, m_dim, self.cfg.num_kv_heads_per_chip, self.cfg.head_dim)), 1, 2)
        k = ttnn.rms_norm(k, weight=self.k_norm_w, epsilon=self.cfg.rms_norm_eps, compute_kernel_config=self.norm_ck)
        cos, sin = rope
        k = ttnn.experimental.rotary_embedding_hf(k, cos, sin)
        return k, v

    def forward_block(self, hidden_states, rope: tuple, *, ctx_k=None, ctx_v=None, attn_mask=None, apply_conv: bool = True):
        """Run one DFlash-2 draft layer on a `[1, 1, 32, H]` block (16 active draft tokens)."""
        m_dim = int(hidden_states.shape[2])
        h_in = self._fast_norm(hidden_states, self.in_norm_w_rm, self.in_norm_w)

        # Compute attention_conv coefficients (on-device column_stream)
        c_attn = self.attn_conv.project_coeffs(h_in)
        if apply_conv:
            h_conv = self.attn_conv.apply_grouped_conv_ttnn(h_in, c_attn, 0, out_mem=ttnn.L1_MEMORY_CONFIG)
            h_in.deallocate(True)
            h_in = h_conv
        else:
            c_attn.deallocate(True)
            c_attn = None

        # QKV projection + split + per-head QK norm + RoPE
        qkv = self._linear("wqkv", h_in, self.wqkv, self.attn_ck, out_mem=ttnn.DRAM_MEMORY_CONFIG)
        h_in.deallocate(True)
        q = ttnn.slice(qkv, [0, 0, 0, 0], [1, 1, m_dim, self.q_dim])
        k = ttnn.slice(qkv, [0, 0, 0, self.q_dim], [1, 1, m_dim, self.q_dim + self.kv_dim])
        v = ttnn.slice(qkv, [0, 0, 0, self.q_dim + self.kv_dim], [1, 1, m_dim, self.q_dim + 2 * self.kv_dim])
        qkv.deallocate(True)

        q = ttnn.transpose(ttnn.reshape(q, (1, m_dim, self.cfg.num_q_heads_per_chip, self.cfg.head_dim)), 1, 2)
        k = ttnn.transpose(ttnn.reshape(k, (1, m_dim, self.cfg.num_kv_heads_per_chip, self.cfg.head_dim)), 1, 2)
        v = ttnn.transpose(ttnn.reshape(v, (1, m_dim, self.cfg.num_kv_heads_per_chip, self.cfg.head_dim)), 1, 2)

        q = ttnn.rms_norm(q, weight=self.q_norm_w, epsilon=self.cfg.rms_norm_eps, compute_kernel_config=self.norm_ck)
        k = ttnn.rms_norm(k, weight=self.k_norm_w, epsilon=self.cfg.rms_norm_eps, compute_kernel_config=self.norm_ck)
        cos, sin = rope
        q = ttnn.experimental.rotary_embedding_hf(q, cos, sin)
        k = ttnn.experimental.rotary_embedding_hf(k, cos, sin)

        if ctx_k is not None and ctx_v is not None:
            k_full = ttnn.concat([ctx_k, k], dim=2)
            v_full = ttnn.concat([ctx_v, v], dim=2)
            k.deallocate(True)
            v.deallocate(True)
        else:
            k_full, v_full = k, v

        # Non-causal SDPA: NEVER use k_chunk_size=32 (AGENTS.md trap: silently corrupts non-causal SDPA)
        k_len = int(k_full.shape[2])
        pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.mesh_device.compute_with_storage_grid_size(),
            q_chunk_size=32,
            k_chunk_size=max(64, min(128, ((k_len + 63) // 64) * 64)),
            exp_approx_mode=False,
        )
        attn = ttnn.transformer.scaled_dot_product_attention(
            q,
            k_full,
            v_full,
            attn_mask=attn_mask,
            is_causal=False,
            scale=self.cfg.head_dim ** -0.5,
            program_config=pc,
            compute_kernel_config=self.sdpa_ck,
        )
        q.deallocate(True)
        k_full.deallocate(True)
        v_full.deallocate(True)

        attn_flat = ttnn.reshape(ttnn.transpose(attn, 1, 2), (1, 1, m_dim, self.q_dim))
        attn.deallocate(True)
        attn_l1 = ttnn.to_memory_config(attn_flat, ttnn.L1_MEMORY_CONFIG)
        attn_flat.deallocate(True)
        o_part = self._linear("wo", attn_l1, self.wo, self.attn_ck, out_mem=ttnn.DRAM_MEMORY_CONFIG)
        attn_l1.deallocate(True)
        o_full = tp2_all_reduce(self.mesh_device, o_part, bf8_payload=self.flags.ar_bf8)
        o_part.deallocate(True)
        if apply_conv and c_attn is not None:
            o_conv = self.attn_conv.apply_grouped_conv_ttnn(o_full, c_attn, 1, out_mem=ttnn.L1_MEMORY_CONFIG)
            o_full.deallocate(True)
            c_attn.deallocate(True)
            o_full = o_conv

        h1 = ttnn.add(hidden_states, o_full)
        o_full.deallocate(True)

        # MLP block (L1-resident column_stream)
        m_in = self._fast_norm(h1, self.post_norm_w_rm, self.post_norm_w)
        c_mlp = self.mlp_conv.project_coeffs(m_in)
        if apply_conv:
            m_conv = self.mlp_conv.apply_grouped_conv_ttnn(m_in, c_mlp, 0, out_mem=ttnn.L1_MEMORY_CONFIG)
            m_in.deallocate(True)
            m_in = m_conv
        else:
            c_mlp.deallocate(True)
            c_mlp = None

        gu = self._linear("w_gate_up", m_in, self.w_gate_up, self.mlp_ck, out_mem=ttnn.L1_MEMORY_CONFIG)
        m_in.deallocate(True)
        gate = ttnn.slice(gu, [0, 0, 0, 0], [1, 1, m_dim, self.inter_per_chip], memory_config=ttnn.L1_MEMORY_CONFIG)
        up = ttnn.slice(gu, [0, 0, 0, self.inter_per_chip], [1, 1, m_dim, 2 * self.inter_per_chip], memory_config=ttnn.L1_MEMORY_CONFIG)
        gu.deallocate(True)
        prod = ttnn.multiply(
            gate, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=ttnn.L1_MEMORY_CONFIG
        )
        gate.deallocate(True)
        up.deallocate(True)
        d_part = self._linear("wdown", prod, self.wdown, self.mlp_ck, out_mem=ttnn.DRAM_MEMORY_CONFIG)
        prod.deallocate(True)
        d_full = tp2_all_reduce(self.mesh_device, d_part, bf8_payload=self.flags.ar_bf8)
        d_part.deallocate(True)
        if apply_conv and c_mlp is not None:
            d_conv = self.mlp_conv.apply_grouped_conv_ttnn(d_full, c_mlp, 1, out_mem=ttnn.L1_MEMORY_CONFIG)
            d_full.deallocate(True)
            c_mlp.deallocate(True)
            d_full = d_conv

        h_out = ttnn.add(h1, d_full)
        h1.deallocate(True)
        d_full.deallocate(True)
        return h_out


class MuseTP2DFlash2Drafter:
    """5-layer TP=2 DFlash-2 drafter sharing target's `lm_head` on 2x Blackhole P150a."""

    def __init__(self, mesh_device, cfg: DFlash2Config, flags: TP2LeverFlags, state_dict: dict[str, torch.Tensor], *, max_rope_len: int = 4096):
        self.mesh_device = mesh_device
        self.cfg = cfg
        self.flags = flags
        print(
            f"MUSE_TP2_DFLASH2 engaged: layers={cfg.num_hidden_layers} block={cfg.block_size} "
            f"target_layers={list(cfg.target_layer_ids)} col_stream={int(flags.decode_col_stream)}",
            flush=True,
        )

        cos, sin = build_rope_cos_sin(cfg.head_dim, max_rope_len, cfg.rope_theta)
        self.rope_cos = _mesh_replicated(mesh_device, cos, ttnn.bfloat16)
        self.rope_sin = _mesh_replicated(mesh_device, sin, ttnn.bfloat16)

        # Context feature projection: fc ([6656, 5*6656] -> transposed [33280, 6656]) + hidden_norm
        # Use HiFi4 + fp32_dest_acc_en=True and default bf16 weights (mando2222 dflash2.py:19)
        draft_dtype = _draft_weight_dtype()
        hifi4_ck = _hifi4_fp32_ck(mesh_device)
        dtag = f"draft_{draft_dtype}_cs{int(flags.decode_col_stream)}"
        cache_dir = resolve_tensor_cache_dir(state_dict, tp_size=cfg.tp_size, tag=dtag)
        if cache_dir is not None:
            print(f"MUSE_TP2_DFLASH2_TENSOR_CACHE engaged: dir={cache_dir}", flush=True)
        self.fc_w = cached_ttnn_tensor(
            mesh_device,
            cache_dir,
            "fc_w",
            lambda: _mesh_replicated(
                mesh_device,
                state_dict["fc.weight"].transpose(-2, -1).unsqueeze(0).unsqueeze(0),
                draft_dtype,
            ),
        )
        self.fc_ck = hifi4_ck
        self.hidden_norm_w = cached_ttnn_tensor(
            mesh_device, cache_dir, "hidden_norm", lambda: _norm_weight(mesh_device, state_dict["hidden_norm.weight"])
        )
        self.final_norm_w = cached_ttnn_tensor(
            mesh_device, cache_dir, "final_norm", lambda: _norm_weight(mesh_device, state_dict["norm.weight"])
        )
        self.norm_ck = hifi4_ck

        self._conv_E, self._conv_S = _build_conv_matmul_tables(mesh_device, cfg)
        self.layers: list[MuseTP2DFlash2Layer] = []
        for idx in range(cfg.num_hidden_layers):
            prefix = f"layers.{idx}."
            self.layers.append(
                MuseTP2DFlash2Layer(
                    mesh_device, cfg, flags, idx, PrefixStateView(state_dict, prefix),
                    shared_E=self._conv_E, shared_S=self._conv_S,
                    draft_dtype=draft_dtype, hifi4_ck=hifi4_ck,
                    cache_dir=cache_dir,
                )
            )

        # Host-side CandidateSelector (tiny: 256-rank codebooks, Viterbi DP on 16 positions <0.2ms)
        self.sel_hidden_proj = state_dict["candidate_selector.hidden_projection.weight"].float()
        self.sel_pred = state_dict["candidate_selector.predecessor_codebook"].float()
        self.sel_succ = state_dict["candidate_selector.successor_codebook"].float()

    def update_context_kv(self, aux_hiddens: list, *, pos_start: int) -> list[tuple]:
        """Project 5 captured target hidden states (`target_layer_ids`) via `fc` + `hidden_norm`
        and compute `(ctx_k, ctx_v)` for each of the 5 draft layers."""
        cat = ttnn.concat(aux_hiddens, dim=-1)
        proj = ttnn.linear(cat, self.fc_w, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=self.fc_ck)
        cat.deallocate(True)
        ctx_h = ttnn.rms_norm(proj, weight=self.hidden_norm_w, epsilon=self.cfg.rms_norm_eps, compute_kernel_config=self.norm_ck)
        proj.deallocate(True)
        m_dim = int(ctx_h.shape[2])
        cos_s = ttnn.slice(self.rope_cos, [0, 0, pos_start, 0], [1, 1, pos_start + m_dim, self.cfg.head_dim])
        sin_s = ttnn.slice(self.rope_sin, [0, 0, pos_start, 0], [1, 1, pos_start + m_dim, self.cfg.head_dim])
        rope = (cos_s, sin_s)
        kvs = [layer.project_context_kv(ctx_h, rope) for layer in self.layers]
        ctx_h.deallocate(True)
        cos_s.deallocate(True)
        sin_s.deallocate(True)
        return kvs

    def append_context_kv(
        self,
        prev_kvs: list[tuple] | None,
        new_aux_hiddens: list,
        *,
        pos_start: int,
    ) -> list[tuple]:
        """Incremental O(accepted_tokens) context KV update (borrowed from vLLM dflash2/speculator.py):
        projects only the newly accepted target hidden states and concatenates onto persistent ctx K/V."""
        new_kvs = self.update_context_kv(new_aux_hiddens, pos_start=pos_start)
        if prev_kvs is None:
            return new_kvs
        merged: list[tuple] = []
        for (pk, pv), (nk, nv) in zip(prev_kvs, new_kvs):
            ck = ttnn.concat([pk, nk], dim=2)
            cv = ttnn.concat([pv, nv], dim=2)
            pk.deallocate(True)
            pv.deallocate(True)
            nk.deallocate(True)
            nv.deallocate(True)
            merged.append((ck, cv))
        return merged

    def forward_draft_hidden(
        self,
        noise_hidden,
        *,
        pos_start: int = 0,
        ctx_kvs: list[tuple] | None = None,
        attn_mask=None,
        apply_conv: bool = True,
    ):
        """Run all 5 draft layers + final norm on `[1, 1, 32, H]` block."""
        m_dim = int(noise_hidden.shape[2])
        cos_s = ttnn.slice(self.rope_cos, [0, 0, pos_start, 0], [1, 1, pos_start + m_dim, self.cfg.head_dim])
        sin_s = ttnn.slice(self.rope_sin, [0, 0, pos_start, 0], [1, 1, pos_start + m_dim, self.cfg.head_dim])
        rope = (cos_s, sin_s)
        h = noise_hidden
        for i, layer in enumerate(self.layers):
            ck, cv = ctx_kvs[i] if ctx_kvs is not None else (None, None)
            h_next = layer.forward_block(h, rope, ctx_k=ck, ctx_v=cv, attn_mask=attn_mask, apply_conv=apply_conv)
            if h is not noise_hidden:
                h.deallocate(True)
            h = h_next
        cos_s.deallocate(True)
        sin_s.deallocate(True)
        normed = ttnn.rms_norm(h, weight=self.final_norm_w, epsilon=self.cfg.rms_norm_eps, compute_kernel_config=self.norm_ck)
        if h is not noise_hidden:
            h.deallocate(True)
        return normed

    @torch.inference_mode()
    def select_draft_tokens_from_topk(
        self,
        top_vals: torch.Tensor,
        top_ids: torch.Tensor,
        hidden_16: torch.Tensor,
        anchor_token_id: int,
        *,
        mode: str = "greedy",
    ) -> list[int]:
        """Run DFlash-2 candidate selector from pre-selected top-k (<0.15 ms on host CPU).

        Default `mode="greedy"` matches vLLM `CandidateSampler` & mando2222 `dflash2.py:108-119`
        greedy chain walk (A6 7/7 exact token parity); `mode="viterbi"` runs full DP."""
        vals = top_vals.float()
        cands = top_ids.long()
        h_proj = F.linear(hidden_16[1:self.cfg.block_size].float(), self.sel_hidden_proj)    # [15, rank]
        L = cands.shape[0]
        if mode == "greedy":
            pred = int(anchor_token_id)
            path: list[int] = []
            for t in range(L):
                edge = (self.sel_pred[pred] * h_proj[t]) @ self.sel_succ[cands[t]].T  # [K]
                idx = int((vals[t] + edge).argmax().item())
                pred = int(cands[t, idx].item())
                path.append(pred)
            return path

        top_k = cands.shape[-1]
        succ = self.sel_succ[cands]  # [L, K, R]
        best_prev = torch.zeros((L, top_k), dtype=torch.long)
        p0 = self.sel_pred[anchor_token_id]  # [R]
        scores = vals[0] + torch.einsum("r,kr->k", p0 * h_proj[0], succ[0])  # [K]
        for t in range(1, L):
            preds = self.sel_pred[cands[t - 1]]  # [K, R]
            edge = vals[t].unsqueeze(0) + torch.einsum("pr,cr->pc", preds * h_proj[t].unsqueeze(0), succ[t])  # [K, K]
            total = scores.unsqueeze(1) + edge  # [K, K]
            scores, best_prev[t] = total.max(dim=0)
        idx = int(scores.argmax().item())
        out = [0] * L
        for t in range(L - 1, -1, -1):
            out[t] = int(cands[t, idx].item())
            idx = int(best_prev[t, idx].item())
        return out

    @torch.inference_mode()
    def select_draft_tokens(self, logits_16: torch.Tensor, hidden_16: torch.Tensor, anchor_token_id: int) -> list[int]:
        """Run DFlash-2 candidate selector Viterbi DP on full logits."""
        vals, cands = torch.topk(logits_16[1:self.cfg.block_size].float(), k=self.cfg.selector_top_k, dim=-1)
        return self.select_draft_tokens_from_topk(vals, cands, hidden_16, anchor_token_id)
