# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""QWEN36_PP2_PREFILL=1: Lockstep SIMD Pipeline-Parallel (PP=2) Prefill with TP=2 Decode handoff.

Exploits Qwen3.8-27B's exact 32-layer symmetry (layers 0..31 and 32..63 have identical
GDN/Attention layer positions and weight shapes) on a 2-card (1, 2) Blackhole P150a mesh:
  - Card 0 runs layers 0..31 at FULL width on all 110 Tensix cores (zero AGMM, zero RS,
    zero distributed-norm AG) on chunk t.
  - Card 1 simultaneously runs layers 32..63 at FULL width on all 110 Tensix cores on chunk t-1.
  - One single 32-layer trace on the (1, 2) MeshDevice drives both cards in lockstep SIMD.
  - Between steps, ONE [1, 1, 2048, 5120] bf8_b activation (10.5 MB, ~0.3 ms on 1 cable)
    moves Card 0's layer-31 output to Card 1 as layer-32 input.
  - Reuses our battle-tested half-width GDN Turbo (HK=8, HV=24) and SDPA QPAIR (NH=12, NKV=2)
    in two halves (h0, h1) per layer, so h0/h1 match TP=2 Card 0 / Card 1 shard layouts directly.
  - At end of prefill, syncs the KV blocks and final GDN states into the TP=2 decode buffers so
    TP=2 decode + MTP continue seamlessly.

Default OFF (QWEN36_PP2_PREFILL=0). Fail-closed warmup self-test compares 1 chunk of PP=2
(stage 0 -> handoff -> stage 1) against TP=2 on the loaded model weights (pcc >= 0.990) plus a
MUSTFAIL wrong-input rung (negated handoff, pcc <= 0.5).
"""

import os
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen36.tt import tp_common as tpc
from models.demos.blackhole.qwen36.tt.attention import attn_pf_gate, attn_pf_qknorm_rope
from models.demos.blackhole.qwen36.tt.gdn import gdn_turbo

ENV = "QWEN36_PP2_PREFILL"
MUSTFAIL_ENV = "QWEN36_PP2_PREFILL_MUSTFAIL"
TILE = 32

_ENGAGED_LOGGED = False


def enabled() -> bool:
    v = os.environ.get(ENV, "0").strip()
    if v not in ("0", "1"):
        raise ValueError(f"{ENV} must be 0 or 1; got {v!r}")
    mf = os.environ.get(MUSTFAIL_ENV, "0").strip()
    if mf not in ("0", "1"):
        raise ValueError(f"{MUSTFAIL_ENV} must be 0 or 1; got {mf!r}")
    if mf == "1" and v != "1":
        raise ValueError(f"{MUSTFAIL_ENV}=1 requires {ENV}=1")
    return v == "1"


def mustfail() -> bool:
    return os.environ.get(MUSTFAIL_ENV, "0").strip() == "1"


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = float(af.norm() * bf.norm())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max()) == 0.0 else 0.0
    return float((af * bf).sum() / denom)


def _linear_110c_cfg(m: int, k: int, n: int, grid=(11, 10), fused_activation=None):
    """110-core transpose_mcast 2D-mcast MatmulMultiCoreReuseMultiCastProgramConfig for M=2048."""
    gx, gy = grid
    mt, kt, nt = -(-m // TILE), -(-k // TILE), -(-n // TILE)
    pcm = -(-mt // gx)
    pcn = -(-nt // gy)
    # Pick largest out_subblock (h*w <= 4 for fp32 dest acc) dividing pcm and pcn.
    osh = 2 if (pcm % 2 == 0) else 1
    osw = 1
    for cand in (4, 2, 1):
        if pcn % cand == 0 and osh * cand <= 4:
            osw = cand
            break
    in0_bw = 1
    for cand in (16, 10, 8, 4, 2, 1):
        if kt % cand == 0:
            # Conservative L1 CB estimate (in0 bf8=1088, in1 bf4=576, out+interm bf16+bf16=4096)
            est_l1 = 2 * pcm * cand * 1088 + 2 * cand * pcn * 576 + pcm * pcn * 4096
            if est_l1 <= 1_150_000:
                in0_bw = cand
                break
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(gx, gy),
        in0_block_w=in0_bw,
        out_subblock_h=osh,
        out_subblock_w=osw,
        per_core_M=pcm,
        per_core_N=pcn,
        transpose_mcast=True,
        fused_activation=fused_activation,
        fuse_batch=False,
    )


def _to_torch_devs(t) -> List[torch.Tensor]:
    return [ttnn.to_torch(dt) for dt in ttnn.get_device_tensors(t)]


def _pack_pair_tensor(t_card0: torch.Tensor, t_card1: torch.Tensor, mesh, dtype, layout=ttnn.TILE_LAYOUT):
    """Place t_card0 on dev 0 and t_card1 on dev 1 along dim 0 (ShardTensorToMesh dim=0)."""
    # Ensure leading dim 0 is 1 so cat along dim 0 produces [2, ...] -> each card gets [1, ...].
    a0 = t_card0.contiguous()
    a1 = t_card1.contiguous()
    if a0.shape[0] != 1:
        a0 = a0.unsqueeze(0)
        a1 = a1.unsqueeze(0)
    cat = torch.cat([a0, a1], dim=0).contiguous()
    return ttnn.from_torch(
        cat,
        dtype=dtype,
        layout=layout,
        device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _ag_async(tensor, dim: int, tt_ccl, args):
    """Safe 2-link all_gather_async with barrier_semaphore for 1-cable P150a (1, 2) mesh."""
    return ttnn.experimental.all_gather_async(
        tensor,
        persistent_output_buffer=None,
        dim=dim,
        multi_device_global_semaphore=tt_ccl.get_and_cycle_ag_semaphore_handles(),
        num_links=2,
        topology=args.ccl_topology(),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        barrier_semaphore=tt_ccl.get_and_cycle_barrier_semaphore_handle(),
    )


def _pack_pair_full_weight(w_lo, w_hi, cat_dim: int, mesh, tt_ccl, args, is_card0, is_card1):
    """Assemble full-width weight on dev 0 (from w_lo) and dev 1 (from w_hi) 100% ON DEVICE (<1 ms)."""
    _dram = ttnn.DRAM_MEMORY_CONFIG
    dt = w_lo.dtype
    orig_rank = len(w_lo.shape)
    R, C = int(w_lo.shape[-2]), int(w_lo.shape[-1])
    ag_dim = 3 if cat_dim == -1 else 2

    def _ag(w):
        w4 = ttnn.reshape(w, (1, 1, R, C)) if orig_rank != 4 else w
        wb = ttnn.typecast(w4, ttnn.bfloat16) if dt != ttnn.bfloat16 else w4
        g = _ag_async(wb, ag_dim, tt_ccl, args)
        if wb is not w4:
            ttnn.deallocate(wb)
        return g

    lo_full = _ag(w_lo)
    hi_full = _ag(w_hi)
    s0 = ttnn.multiply(lo_full, is_card0, memory_config=_dram)
    ttnn.deallocate(lo_full)
    s1 = ttnn.multiply(hi_full, is_card1, memory_config=_dram)
    ttnn.deallocate(hi_full)
    comb = ttnn.add(s0, s1, memory_config=_dram)
    ttnn.deallocate(s0)
    ttnn.deallocate(s1)
    out = ttnn.typecast(comb, dt) if dt != ttnn.bfloat16 else comb
    if out is not comb:
        ttnn.deallocate(comb)
    if orig_rank == 2:
        out_r = ttnn.reshape(out, (int(out.shape[-2]), int(out.shape[-1])))
        return out_r
    return out


def _pack_pair_half_weight(w_lo, w_hi, shard_idx: int, mesh, tt_ccl, args, is_card0, is_card1):
    """Pick shard `shard_idx` (0 or 1) from w_lo for dev 0 and w_hi for dev 1, 100% ON DEVICE (<1 ms)."""
    _dram = ttnn.DRAM_MEMORY_CONFIG
    dt = w_lo.dtype
    orig_rank = len(w_lo.shape)
    R, C = int(w_lo.shape[-2]), int(w_lo.shape[-1])

    def _pick(w):
        w4 = ttnn.reshape(w, (1, 1, R, C)) if orig_rank != 4 else w
        wb = ttnn.typecast(w4, ttnn.bfloat16) if dt != ttnn.bfloat16 else w4
        g = _ag_async(wb, 0, tt_ccl, args)
        if wb is not w4:
            ttnn.deallocate(wb)
        sl = ttnn.slice(g, (shard_idx, 0, 0, 0), (shard_idx + 1, 1, R, C))
        ttnn.deallocate(g)
        return sl

    lo_s = _pick(w_lo)
    hi_s = _pick(w_hi)
    s0 = ttnn.multiply(lo_s, is_card0, memory_config=_dram)
    ttnn.deallocate(lo_s)
    s1 = ttnn.multiply(hi_s, is_card1, memory_config=_dram)
    ttnn.deallocate(hi_s)
    comb = ttnn.add(s0, s1, memory_config=_dram)
    ttnn.deallocate(s0)
    ttnn.deallocate(s1)
    out = ttnn.typecast(comb, dt) if dt != ttnn.bfloat16 else comb
    if out is not comb:
        ttnn.deallocate(comb)
    if orig_rank == 2:
        return ttnn.reshape(out, (R, C))
    return out


def _pack_pair_norm_weight(norm_lo, norm_hi, dim: int, mesh):
    """Pack [1, 1, 1, dim] TILE RMSNorm weight (with 1+w already folded) for dev 0 / dev 1."""
    n_lo = getattr(norm_lo, "norm", norm_lo)
    n_hi = getattr(norm_hi, "norm", norm_hi)
    w_lo = _to_torch_devs(n_lo.weight)[0].reshape(-1)[:dim].reshape(1, 1, 1, dim).to(torch.bfloat16)
    w_hi = _to_torch_devs(n_hi.weight)[0].reshape(-1)[:dim].reshape(1, 1, 1, dim).to(torch.bfloat16)
    return _pack_pair_tensor(w_lo, w_hi, mesh, ttnn.bfloat16, ttnn.TILE_LAYOUT)


def _pack_gdn_turbo_consts(gdn_lo, gdn_hi, shard_idx: int, mesh):
    """Assemble gdn_turbo layer_consts for shard_idx (0 or 1) on dev 0 (gdn_lo) and dev 1 (gdn_hi)."""
    D = gdn_lo.qkv_dim_tp
    Nv = gdn_lo.Nv
    Dv = gdn_lo.Dv
    _dram = ttnn.DRAM_MEMORY_CONFIG

    # 1. taps_tile: [4, 32, D] per device -> stack along dim 0 with ShardTensorToMesh(dim=0) -> [1, 4, 32, D]?
    # gdn_turbo.firt2_call expects taps_tile with per-device shape [4, 32, D] (4*D/32 tiles).
    taps_per_dev = []
    for gdn in (gdn_lo, gdn_hi):
        rows = []
        for t in gdn.tw["conv_taps"]:
            h = _to_torch_devs(t)[shard_idx].reshape(-1)[:D].to(torch.bfloat16)
            rows.append(h.reshape(1, 1, D).expand(1, 32, D))
        taps_per_dev.append(torch.cat(rows, dim=0).unsqueeze(0))  # [1, 4, 32, D]
    taps_tile = ttnn.from_torch(
        torch.cat(taps_per_dev, dim=0).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        memory_config=_dram,
    )

    # QWEN36_GDN_G_FP32 (issue #71): when the loader built the fp32 gate copies, pack FLOAT32 tiles from them;
    # gdn_turbo.ab_bg_f32_call reads the tile dtype and runs its fp32 gate. Otherwise bf16 exactly as before.
    g32 = all("neg_exp_A_f32" in g.tw and "dt_bias_f32" in g.tw for g in (gdn_lo, gdn_hi))
    tdt, ddt = (torch.float32, ttnn.float32) if g32 else (torch.bfloat16, ttnn.bfloat16)

    def _rowrep32(key):
        shards = []
        for gdn in (gdn_lo, gdn_hi):
            v = _to_torch_devs(gdn.tw[key])[shard_idx].reshape(-1)[:Nv].to(tdt)
            row = torch.zeros(32, dtype=tdt)
            row[:Nv] = v
            shards.append(row.reshape(1, 1, 1, 32).expand(1, 1, 32, 32).contiguous())
        return ttnn.from_torch(
            torch.cat(shards, dim=0).contiguous(),
            dtype=ddt,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
            memory_config=_dram,
        )

    dtb_tile = _rowrep32("dt_bias_f32" if g32 else "dt_bias")
    aneg_tile = _rowrep32("neg_exp_A_f32" if g32 else "neg_exp_A")
    if g32 and not getattr(_pack_gdn_turbo_consts, "_g32_logged", False):
        _pack_gdn_turbo_consts._g32_logged = True
        print("QWEN36_GDN_TURBO g_fp32 engaged: dtb/aneg FLOAT32 (PP=2 lockstep pack)", flush=True)

    # w_norm32: [1, 1, 32, Dv] per device
    nw_shards = []
    for gdn in (gdn_lo, gdn_hi):
        nw = _to_torch_devs(gdn.tw["norm_w"])[0].reshape(-1)[:Dv].to(torch.bfloat16)
        nw_shards.append(nw.reshape(1, 1, 1, Dv).expand(1, 1, 32, Dv).contiguous())
    w_norm32 = ttnn.from_torch(
        torch.cat(nw_shards, dim=0).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        memory_config=_dram,
    )
    return dict(taps_tile=taps_tile, dtb_tile=dtb_tile, aneg_tile=aneg_tile, w_norm32=w_norm32)


@dataclass
class _PP2LayerPair:
    idx_lo: int
    idx_hi: int
    is_full_attention: bool
    attn_norm_w: object
    ff_norm_w: object
    w1_0: object
    w1_1: object
    w3_0: object
    w3_1: object
    w2: object
    # GDN fields (when not is_full_attention)
    qkvz_0: object = None
    qkvz_1: object = None
    gdn_out: object = None
    consts_0: dict = None
    consts_1: dict = None
    rec_0: object = None
    rec_1: object = None
    conv_0: object = None
    conv_1: object = None
    # Attention fields (when is_full_attention)
    wqkv_0: object = None
    wqkv_1: object = None
    attn_wo: object = None
    q_norm: object = None
    k_norm: object = None
    pp_k0: object = None
    pp_v0: object = None
    pp_k1: object = None
    pp_v1: object = None
    attn_pair_idx: int = -1


class PP2PrefillEngine:
    """Lockstep SIMD PP=2 Prefill engine for 64-layer Qwen3.8-27B on 2x P150a (1, 2) mesh."""

    def __init__(self, model, chunk_size: int = 2048):
        self.model = model
        self.mesh = model.mesh_device
        self.args = model.args
        self.tt_ccl = model.tt_ccl
        self.chunk_size = chunk_size
        self.num_layers = len(model.layers)
        if self.num_layers % 2 != 0:
            raise RuntimeError(f"QWEN36_PP2_PREFILL requires even layer count; got {self.num_layers}")
        self.half = self.num_layers // 2
        for k in range(self.half):
            if model.layers[k].is_full_attention != model.layers[k + self.half].is_full_attention:
                raise RuntimeError(
                    f"QWEN36_PP2_PREFILL layer symmetry broken at k={k} vs k+{self.half}"
                )

        self._grid = self.mesh.compute_with_storage_grid_size()
        self._grid_tuple = (int(self._grid.x), int(self._grid.y))
        self._ckc_lofi = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=True,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self._ckc_norm = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self._pc_cache = {}
        self.pairs: List[_PP2LayerPair] = []
        self._trace_id = None
        self._trace_out = None
        self._selftested = False

        # Card-selection masks needed both for on-device weight assembly and lockstep trace
        sh0 = ttnn.ShardTensorToMesh(self.mesh, dim=0)
        _dram = ttnn.DRAM_MEMORY_CONFIG
        m0 = torch.cat([torch.ones(1, 1, 1, 1, dtype=torch.bfloat16), torch.zeros(1, 1, 1, 1, dtype=torch.bfloat16)], dim=0)
        m1 = torch.cat([torch.zeros(1, 1, 1, 1, dtype=torch.bfloat16), torch.ones(1, 1, 1, 1, dtype=torch.bfloat16)], dim=0)
        self._is_card0 = ttnn.from_torch(m0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, mesh_mapper=sh0, memory_config=_dram)
        self._is_card1 = ttnn.from_torch(m1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, mesh_mapper=sh0, memory_config=_dram)
        self._is_card0_bf8 = ttnn.from_torch(m0, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=self.mesh, mesh_mapper=sh0, memory_config=_dram)
        self._is_card1_bf8 = ttnn.from_torch(m1, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=self.mesh, mesh_mapper=sh0, memory_config=_dram)
        self._is_card0_3d = ttnn.from_torch(m0.reshape(2, 1, 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, mesh_mapper=sh0, memory_config=_dram)
        self._is_card1_3d = ttnn.from_torch(m1.reshape(2, 1, 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, mesh_mapper=sh0, memory_config=_dram)

        t0 = time.perf_counter()
        self._build_pairs()
        logger.info(
            f"QWEN36_PP2_PREFILL weights assembled: {self.half} lockstep layer pairs "
            f"({sum(p.is_full_attention for p in self.pairs)} attn + "
            f"{sum(not p.is_full_attention for p in self.pairs)} gdn) on grid={self._grid_tuple} "
            f"in {time.perf_counter() - t0:.2f}s"
        )

    def _pc(self, m: int, k: int, n: int, act=None):
        key = (m, k, n, act)
        pc = self._pc_cache.get(key)
        if pc is None:
            pc = _linear_110c_cfg(m, k, n, grid=self._grid_tuple, fused_activation=act)
            self._pc_cache[key] = pc
        return pc

    def _build_pairs(self):
        mesh = self.mesh
        _dram = ttnn.DRAM_MEMORY_CONFIG
        use_bf16_state = os.environ.get("QWEN35_GDN_STATE_BF16") == "1"
        rec_dt = ttnn.bfloat16 if use_bf16_state else ttnn.float32
        rep = ttnn.ReplicateTensorToMesh(mesh)
        attn_i = 0

        for k in range(self.half):
            l_lo = self.model.layers[k]
            l_hi = self.model.layers[k + self.half]
            an_w = _pack_pair_norm_weight(l_lo.attention_norm, l_hi.attention_norm, self.args.dim, mesh)
            fn_w = _pack_pair_norm_weight(l_lo.ffn_norm, l_hi.ffn_norm, self.args.dim, mesh)

            w_lo = l_lo.feed_forward.weights
            w_hi = l_hi.feed_forward.weights
            w1_0 = _pack_pair_half_weight(w_lo.w1, w_hi.w1, 0, mesh, self.tt_ccl, self.args, self._is_card0, self._is_card1)
            w1_1 = _pack_pair_half_weight(w_lo.w1, w_hi.w1, 1, mesh, self.tt_ccl, self.args, self._is_card0, self._is_card1)
            w3_0 = _pack_pair_half_weight(w_lo.w3, w_hi.w3, 0, mesh, self.tt_ccl, self.args, self._is_card0, self._is_card1)
            w3_1 = _pack_pair_half_weight(w_lo.w3, w_hi.w3, 1, mesh, self.tt_ccl, self.args, self._is_card0, self._is_card1)
            w2 = _pack_pair_full_weight(w_lo.w2, w_hi.w2, -2, mesh, self.tt_ccl, self.args, self._is_card0, self._is_card1)

            if l_lo.is_full_attention:
                a_lo, a_hi = l_lo.attention, l_hi.attention
                wqkv_0 = _pack_pair_half_weight(a_lo.tw["wqkv_fused"], a_hi.tw["wqkv_fused"], 0, mesh, self.tt_ccl, self.args, self._is_card0, self._is_card1)
                wqkv_1 = _pack_pair_half_weight(a_lo.tw["wqkv_fused"], a_hi.tw["wqkv_fused"], 1, mesh, self.tt_ccl, self.args, self._is_card0, self._is_card1)
                attn_wo = _pack_pair_full_weight(a_lo.tw["wo"], a_hi.tw["wo"], -2, mesh, self.tt_ccl, self.args, self._is_card0, self._is_card1)
                HD = a_lo.HD
                qn0 = _to_torch_devs(a_lo.tw["q_norm"])[0].reshape(-1)[:HD].to(torch.bfloat16).reshape(1, 1, 1, HD).expand(1, 1, 32, HD)
                qn1 = _to_torch_devs(a_hi.tw["q_norm"])[0].reshape(-1)[:HD].to(torch.bfloat16).reshape(1, 1, 1, HD).expand(1, 1, 32, HD)
                qn = _pack_pair_tensor(qn0, qn1, mesh, ttnn.bfloat16, ttnn.TILE_LAYOUT)
                kn0 = _to_torch_devs(a_lo.tw["k_norm"])[0].reshape(-1)[:HD].to(torch.bfloat16).reshape(1, 1, 1, HD).expand(1, 1, 32, HD)
                kn1 = _to_torch_devs(a_hi.tw["k_norm"])[0].reshape(-1)[:HD].to(torch.bfloat16).reshape(1, 1, 1, HD).expand(1, 1, 32, HD)
                kn = _pack_pair_tensor(kn0, kn1, mesh, ttnn.bfloat16, ttnn.TILE_LAYOUT)
                # Allocate PP=2 KV buffers matching paged_k/v shape & dtype
                kv_shape = a_lo.paged_k.shape
                pp_k0 = ttnn.allocate_tensor_on_device(kv_shape, a_lo.paged_k.dtype, ttnn.TILE_LAYOUT, mesh, _dram)
                pp_v0 = ttnn.allocate_tensor_on_device(kv_shape, a_lo.paged_v.dtype, ttnn.TILE_LAYOUT, mesh, _dram)
                pp_k1 = ttnn.allocate_tensor_on_device(kv_shape, a_lo.paged_k.dtype, ttnn.TILE_LAYOUT, mesh, _dram)
                pp_v1 = ttnn.allocate_tensor_on_device(kv_shape, a_lo.paged_v.dtype, ttnn.TILE_LAYOUT, mesh, _dram)
                self.pairs.append(
                    _PP2LayerPair(
                        idx_lo=k, idx_hi=k + self.half, is_full_attention=True,
                        attn_norm_w=an_w, ff_norm_w=fn_w, w1_0=w1_0, w1_1=w1_1, w3_0=w3_0, w3_1=w3_1, w2=w2,
                        wqkv_0=wqkv_0, wqkv_1=wqkv_1, attn_wo=attn_wo,
                        q_norm=qn, k_norm=kn,
                        pp_k0=pp_k0, pp_v0=pp_v0, pp_k1=pp_k1, pp_v1=pp_v1,
                        attn_pair_idx=attn_i,
                    )
                )
                attn_i += 1
            else:
                g_lo, g_hi = l_lo.attention, l_hi.attention
                qkvz_0 = _pack_pair_half_weight(g_lo.tw["qkvz"], g_hi.tw["qkvz"], 0, mesh, self.tt_ccl, self.args, self._is_card0, self._is_card1)
                qkvz_1 = _pack_pair_half_weight(g_lo.tw["qkvz"], g_hi.tw["qkvz"], 1, mesh, self.tt_ccl, self.args, self._is_card0, self._is_card1)
                gdn_out = _pack_pair_full_weight(g_lo.tw["out"], g_hi.tw["out"], -2, mesh, self.tt_ccl, self.args, self._is_card0, self._is_card1)
                c0 = _pack_gdn_turbo_consts(g_lo, g_hi, 0, mesh)
                c1 = _pack_gdn_turbo_consts(g_lo, g_hi, 1, mesh)
                rec_0 = ttnn.from_torch(
                    torch.zeros(1, g_lo.Nv, g_lo.Dk, g_lo.Dv, dtype=torch.bfloat16 if use_bf16_state else torch.float32),
                    dtype=rec_dt, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram,
                )
                rec_1 = ttnn.from_torch(
                    torch.zeros(1, g_lo.Nv, g_lo.Dk, g_lo.Dv, dtype=torch.bfloat16 if use_bf16_state else torch.float32),
                    dtype=rec_dt, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram,
                )
                conv_0 = ttnn.from_torch(
                    torch.zeros(1, g_lo.K - 1, g_lo.qkv_dim_tp, dtype=torch.bfloat16),
                    dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram,
                )
                conv_1 = ttnn.from_torch(
                    torch.zeros(1, g_lo.K - 1, g_lo.qkv_dim_tp, dtype=torch.bfloat16),
                    dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram,
                )
                self.pairs.append(
                    _PP2LayerPair(
                        idx_lo=k, idx_hi=k + self.half, is_full_attention=False,
                        attn_norm_w=an_w, ff_norm_w=fn_w, w1_0=w1_0, w1_1=w1_1, w3_0=w3_0, w3_1=w3_1, w2=w2,
                        qkvz_0=qkvz_0, qkvz_1=qkvz_1, gdn_out=gdn_out,
                        consts_0=c0, consts_1=c1,
                        rec_0=rec_0, rec_1=rec_1, conv_0=conv_0, conv_1=conv_1,
                    )
                )

        # Persistent zero buffers for fast in-place GDN state reset
        g0 = next(l.attention for l in self.model.layers if not l.is_full_attention)
        self._zero_rec = ttnn.from_torch(
            torch.zeros(1, g0.Nv, g0.Dk, g0.Dv, dtype=torch.bfloat16 if use_bf16_state else torch.float32),
            dtype=rec_dt, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram,
        )
        self._zero_conv = ttnn.from_torch(
            torch.zeros(1, g0.K - 1, g0.qkv_dim_tp, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram,
        )

    def reset_gdn_state(self):
        for p in self.pairs:
            if not p.is_full_attention:
                ttnn.copy(self._zero_rec, p.rec_0)
                ttnn.copy(self._zero_rec, p.rec_1)
                ttnn.copy(self._zero_conv, p.conv_0)
                ttnn.copy(self._zero_conv, p.conv_1)
        if getattr(self, "_prev_h31", None) is not None and getattr(self, "_zero_h31", None) is not None:
            ttnn.copy(self._zero_h31, self._prev_h31)

    def _run_attn_half(self, xn_bf8, wqkv, q_norm, k_norm, pp_k, pp_v, cos_buf, sin_buf,
                       full_pt, chunk_pt, csi_tensor, attn_ref):
        S = self.chunk_size
        NH, NKV, HD = attn_ref.NH, attn_ref.NKV, attn_ref.HD
        _dram = ttnn.DRAM_MEMORY_CONFIG
        _l1 = ttnn.L1_MEMORY_CONFIG

        qkvg = ttnn.linear(
            xn_bf8, wqkv,
            dtype=ttnn.bfloat16,
            memory_config=_dram,
            compute_kernel_config=self._ckc_lofi,
            program_config=self._pc(S, xn_bf8.shape[-1], wqkv.shape[-1]),
        )
        q_dim = NH * HD
        kv_dim = 2 * NKV * HD
        q_flat = ttnn.slice(qkvg, (0, 0, 0, 0), (1, 1, S, q_dim), memory_config=_l1)
        kv = ttnn.slice(qkvg, (0, 0, 0, q_dim), (1, 1, S, q_dim + kv_dim), memory_config=_l1)
        gate_flat = ttnn.slice(qkvg, (0, 0, 0, q_dim + kv_dim), (1, 1, S, q_dim + kv_dim + q_dim), memory_config=_dram)
        ttnn.deallocate(qkvg)

        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            q_flat, kv, num_heads=NH, num_kv_heads=NKV, transpose_k_heads=False, memory_config=_l1
        )
        ttnn.deallocate(q_flat)
        ttnn.deallocate(kv)

        _qn = attn_pf_qknorm_rope._run(q, q_norm, cos_buf, sin_buf, ttnn.bfloat8_b, mf=False)
        ttnn.deallocate(q)
        q = _qn
        _kn = attn_pf_qknorm_rope._run(k, k_norm, cos_buf, sin_buf, attn_ref._kv_k_dtype, mf=False)
        ttnn.deallocate(k)
        k = _kn
        if v.dtype != attn_ref._kv_v_dtype:
            _vc = ttnn.typecast(v, attn_ref._kv_v_dtype)
            ttnn.deallocate(v)
            v = _vc

        ttnn.experimental.paged_fill_cache(pp_k, k, chunk_pt, batch_idx=0)
        ttnn.experimental.paged_fill_cache(pp_v, v, chunk_pt, batch_idx=0)
        ttnn.deallocate(k)
        ttnn.deallocate(v)

        _sdpa_cc, _sdpa_exp = tpc.sdpa_prefill_knobs(attn_ref.sdpa_prefill_cfg, attn_ref._sdpa_streaming)
        sdpa_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self._grid,
            exp_approx_mode=_sdpa_exp,
            q_chunk_size=256,
            k_chunk_size=512 if attn_ref._sdpa_qpair else 256,
            gqa_kv_mcast=True,
        )
        attn_out = ttnn.transformer.chunked_scaled_dot_product_attention(
            input_tensor_q=q,
            input_tensor_k=pp_k,
            input_tensor_v=pp_v,
            page_table_tensor=full_pt,
            chunk_start_idx_tensor=csi_tensor,
            scale=attn_ref.scale,
            program_config=sdpa_cfg,
            compute_kernel_config=_sdpa_cc,
            memory_config=_dram,
        )
        ttnn.deallocate(q)
        gated = attn_pf_gate.run(attn_out, gate_flat, NH, HD, out_mc=_dram)
        if gated.dtype != ttnn.bfloat8_b:
            _g8 = ttnn.typecast(gated, ttnn.bfloat8_b)
            ttnn.deallocate(gated)
            gated = _g8
        ttnn.deallocate(attn_out)
        ttnn.deallocate(gate_flat)
        return gated

    def _run_gdn_half(self, xn_bf8, qkvz_w, consts, conv_carry, rec_state, gdn_ref):
        S = self.chunk_size
        _dram = ttnn.DRAM_MEMORY_CONFIG
        qkvzab = ttnn.linear(
            xn_bf8, qkvz_w,
            dtype=ttnn.bfloat16,
            memory_config=_dram,
            compute_kernel_config=self._ckc_lofi,
            program_config=self._pc(S, xn_bf8.shape[-1], qkvz_w.shape[-1]),
        )
        qkvzab = ttnn.reshape(qkvzab, (1, S, qkvzab.shape[-1]))
        _a_col = gdn_ref.qkvz_dim_tp
        _b_col = gdn_ref.qkvz_dim_tp + gdn_ref.Nv + getattr(gdn_ref.args, "gdn_ab_gap", 0)
        _z_col = gdn_ref.qkv_dim_tp
        gated, final_s, conv_new = gdn_turbo.run_turbo_body(
            self.mesh, qkvzab, consts, conv_carry, rec_state,
            S, gdn_ref.qkv_dim_tp, gdn_ref.key_dim_tp, gdn_ref.Nk, gdn_ref.Nv, gdn_ref.Dv,
            _a_col, _b_col, _z_col, mf=False, inplace_state=True,
        )
        ttnn.deallocate(qkvzab)
        if final_s is not rec_state:
            ttnn.copy(final_s, rec_state)
            ttnn.deallocate(final_s)
        ttnn.copy(conv_new, conv_carry)
        ttnn.deallocate(conv_new)
        return gated

    def forward_lockstep_chunk(self, x, cos_buf, sin_buf, csi_tensor, full_pt, chunk_pt):
        """Run all 32 lockstep PP=2 layer pairs on x [1, 1, S, 5120] bf16 DRAM (ZERO per-layer CCL!)."""
        S = self.chunk_size
        eps = self.args.norm_eps
        _dram = ttnn.DRAM_MEMORY_CONFIG

        for p in self.pairs:
            xn = ttnn.rms_norm(
                x, weight=p.attn_norm_w, epsilon=eps,
                compute_kernel_config=self._ckc_norm, memory_config=_dram,
            )
            xn_bf8 = ttnn.typecast(xn, ttnn.bfloat8_b)
            ttnn.deallocate(xn)

            if p.is_full_attention:
                attn_ref = self.model.layers[p.idx_lo].attention
                g0 = self._run_attn_half(
                    xn_bf8, p.wqkv_0, p.q_norm, p.k_norm, p.pp_k0, p.pp_v0,
                    cos_buf, sin_buf, full_pt, chunk_pt, csi_tensor, attn_ref,
                )
                g1 = self._run_attn_half(
                    xn_bf8, p.wqkv_1, p.q_norm, p.k_norm, p.pp_k1, p.pp_v1,
                    cos_buf, sin_buf, full_pt, chunk_pt, csi_tensor, attn_ref,
                )
                ttnn.deallocate(xn_bf8)
                gated = ttnn.concat([g0, g1], dim=-1, memory_config=_dram)
                ttnn.deallocate(g0)
                ttnn.deallocate(g1)
                attn_out = ttnn.linear(
                    gated, p.attn_wo, dtype=ttnn.bfloat16, memory_config=_dram,
                    compute_kernel_config=self._ckc_lofi,
                    program_config=self._pc(S, gated.shape[-1], p.attn_wo.shape[-1]),
                )
                ttnn.deallocate(gated)
            else:
                gdn_ref = self.model.layers[p.idx_lo].attention
                g0 = self._run_gdn_half(xn_bf8, p.qkvz_0, p.consts_0, p.conv_0, p.rec_0, gdn_ref)
                g1 = self._run_gdn_half(xn_bf8, p.qkvz_1, p.consts_1, p.conv_1, p.rec_1, gdn_ref)
                ttnn.deallocate(xn_bf8)
                gated = ttnn.concat([g0, g1], dim=-1, memory_config=_dram)
                ttnn.deallocate(g0)
                ttnn.deallocate(g1)
                attn_out = ttnn.linear(
                    gated, p.gdn_out, dtype=ttnn.bfloat16, memory_config=_dram,
                    compute_kernel_config=self._ckc_lofi,
                    program_config=self._pc(S, gated.shape[-1], p.gdn_out.shape[-1]),
                )
                ttnn.deallocate(gated)

            h = ttnn.add(x, attn_out, memory_config=_dram)
            ttnn.deallocate(x)
            ttnn.deallocate(attn_out)

            # Full-width 110c MLP (split N=17408 into two 8704 halves so L1 CBs stay <=1.05 MB < 1.50 MB!)
            fn = ttnn.rms_norm(
                h, weight=p.ff_norm_w, epsilon=eps,
                compute_kernel_config=self._ckc_norm, memory_config=_dram,
            )
            fn_bf8 = ttnn.typecast(fn, ttnn.bfloat8_b)
            ttnn.deallocate(fn)

            g0 = ttnn.linear(
                fn_bf8, p.w1_0, dtype=ttnn.bfloat8_b, memory_config=_dram,
                compute_kernel_config=self._ckc_lofi,
                program_config=self._pc(S, fn_bf8.shape[-1], p.w1_0.shape[-1], act=(ttnn.UnaryOpType.SILU, True)),
            )
            u0 = ttnn.linear(
                fn_bf8, p.w3_0, dtype=ttnn.bfloat8_b, memory_config=_dram,
                compute_kernel_config=self._ckc_lofi,
                program_config=self._pc(S, fn_bf8.shape[-1], p.w3_0.shape[-1]),
            )
            mid0 = ttnn.multiply(g0, u0, dtype=ttnn.bfloat8_b, memory_config=_dram)
            ttnn.deallocate(g0)
            ttnn.deallocate(u0)

            g1 = ttnn.linear(
                fn_bf8, p.w1_1, dtype=ttnn.bfloat8_b, memory_config=_dram,
                compute_kernel_config=self._ckc_lofi,
                program_config=self._pc(S, fn_bf8.shape[-1], p.w1_1.shape[-1], act=(ttnn.UnaryOpType.SILU, True)),
            )
            u1 = ttnn.linear(
                fn_bf8, p.w3_1, dtype=ttnn.bfloat8_b, memory_config=_dram,
                compute_kernel_config=self._ckc_lofi,
                program_config=self._pc(S, fn_bf8.shape[-1], p.w3_1.shape[-1]),
            )
            ttnn.deallocate(fn_bf8)
            mid1 = ttnn.multiply(g1, u1, dtype=ttnn.bfloat8_b, memory_config=_dram)
            ttnn.deallocate(g1)
            ttnn.deallocate(u1)

            mid = ttnn.concat([mid0, mid1], dim=-1, memory_config=_dram)
            ttnn.deallocate(mid0)
            ttnn.deallocate(mid1)
            ff_out = ttnn.linear(
                mid, p.w2, dtype=ttnn.bfloat16, memory_config=_dram,
                compute_kernel_config=self._ckc_lofi,
                program_config=self._pc(S, mid.shape[-1], p.w2.shape[-1]),
            )
            ttnn.deallocate(mid)
            x = ttnn.add(h, ff_out, memory_config=_dram)
            ttnn.deallocate(h)
            ttnn.deallocate(ff_out)

        return x

    def handoff_card0_to_card1(self, h_out, mf: bool = False):
        """Move Card 0's layer-31 output [1, 1, S, 5120] to Card 1 via 10.5 MB bf8 all_gather_async."""
        h8 = ttnn.typecast(h_out, ttnn.bfloat8_b)
        gathered = _ag_async(h8, 0, self.tt_ccl, self.args)
        ttnn.deallocate(h8)
        # gathered has shape [2, 1, S, 5120] on both cards; index 0 is Card 0's layer-31 output!
        h31_bf8 = ttnn.slice(gathered, (0, 0, 0, 0), (1, 1, self.chunk_size, self.args.dim))
        ttnn.deallocate(gathered)
        h31 = ttnn.typecast(h31_bf8, ttnn.bfloat16)
        ttnn.deallocate(h31_bf8)
        if mf:
            h31_bad = ttnn.neg(h31, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(h31)
            h31 = h31_bad
        return h31

    def _init_trace_buffers(self, page_table: torch.Tensor):
        mesh = self.mesh
        S = self.chunk_size
        _dram = ttnn.DRAM_MEMORY_CONFIG
        rep = ttnn.ReplicateTensorToMesh(mesh)
        sh0 = ttnn.ShardTensorToMesh(mesh, dim=0)
        block_size = 2048
        for p in self.pairs:
            if p.is_full_attention:
                block_size = int(p.pp_k0.shape[2])
                break
        self.block_size = block_size
        blocks_per_chunk = S // block_size

        self._zero_h31 = ttnn.from_torch(
            torch.zeros(1, 1, S, self.args.dim, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram,
        )
        self._prev_h31 = ttnn.from_torch(
            torch.zeros(1, 1, S, self.args.dim, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram,
        )
        self._tok_buf = ttnn.from_torch(
            torch.zeros(1, S, dtype=torch.int32),
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram,
        )
        # Per-card sharded cos/sin/csi/page_tables (Card 0 = chunk t, Card 1 = chunk t-1)
        # 1D [2] sharded on dim=0 -> [1] per device, matching model._chunk_start_idx_tensor
        self._csi_buf = ttnn.from_torch(
            torch.zeros(2, dtype=torch.int32),
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=sh0, memory_config=_dram,
        )
        pt_w = max(32, ((int(page_table.shape[1]) + 31) // 32) * 32)
        self._pt_width = pt_w
        self._full_pt_buf = ttnn.from_torch(
            torch.zeros(2, pt_w, dtype=torch.int32),
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=sh0, memory_config=_dram,
        )
        self._chunk_pt_buf = ttnn.from_torch(
            torch.zeros(2, blocks_per_chunk, dtype=torch.int32),
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=sh0, memory_config=_dram,
        )
        rope_dim = int(self.model.rope.cos_cpu.shape[-1])
        self._cos_buf = ttnn.from_torch(
            torch.zeros(2, 1, S, rope_dim, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=sh0, memory_config=_dram,
        )
        self._sin_buf = ttnn.from_torch(
            torch.zeros(2, 1, S, rope_dim, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=sh0, memory_config=_dram,
        )
        self._sync_pt_buf = ttnn.from_torch(
            torch.zeros(1, 1, dtype=torch.int32),
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram,
        )

    def _traced_step_body(self, mf: bool = False):
        S = self.chunk_size
        _dram = ttnn.DRAM_MEMORY_CONFIG
        emb = self.model.embd(self._tok_buf)
        emb = ttnn.reshape(emb, (1, 1, S, emb.shape[-1]))
        emb = ttnn.to_memory_config(emb, _dram)
        if int(emb.shape[-1]) < self.args.dim:
            emb_full = _ag_async(emb, 3, self.tt_ccl, self.args)
            ttnn.deallocate(emb)
            emb = emb_full
        # Card 0 selects emb(chunk t), Card 1 selects prev_h31(chunk t-1)
        x0 = ttnn.multiply(emb, self._is_card0, memory_config=_dram)
        ttnn.deallocate(emb)
        x1 = ttnn.multiply(self._prev_h31, self._is_card1, memory_config=_dram)
        x = ttnn.add(x0, x1, memory_config=_dram)
        ttnn.deallocate(x0)
        ttnn.deallocate(x1)

        out = self.forward_lockstep_chunk(
            x, self._cos_buf, self._sin_buf, self._csi_buf, self._full_pt_buf, self._chunk_pt_buf
        )
        h31 = self.handoff_card0_to_card1(out, mf=mf)
        ttnn.copy(h31, self._prev_h31)
        ttnn.deallocate(h31)
        return out

    def _mask0(self, t):
        return self._is_card0_3d if len(t.shape) == 3 else self._is_card0

    def _mask1(self, t):
        return self._is_card1_3d if len(t.shape) == 3 else self._is_card1

    def _zero_card1_gdn_state(self):
        """Zero Card 1's GDN state (after step t=0 dummy fill) while preserving Card 0's chunk-0 state."""
        _dram = ttnn.DRAM_MEMORY_CONFIG
        for p in self.pairs:
            if not p.is_full_attention:
                for buf in (p.rec_0, p.rec_1, p.conv_0, p.conv_1):
                    z = ttnn.multiply(buf, self._mask0(buf), memory_config=_dram)
                    ttnn.copy(z, buf)
                    ttnn.deallocate(z)

    def prepare_and_selftest(self, page_table: torch.Tensor):
        """Eagerly allocate buffers, run fail-closed PP=2 vs TP=2 self-test, and warm all post-trace helpers.

        MUST run BEFORE any trace is parked (#48536: a post-park compile clobbers parked traces).
        """
        if self._selftested:
            return
        self._init_trace_buffers(page_table)
        mesh = self.mesh
        S = self.chunk_size
        sh0 = ttnn.ShardTensorToMesh(mesh, dim=0)
        rep = ttnn.ReplicateTensorToMesh(mesh)

        # Deterministic synthetic 2048-token chunk (small token ids in vocab)
        toks = torch.arange(1, S + 1, dtype=torch.int32).reshape(1, S)
        pt_row = page_table[:, : self._pt_width].contiguous()
        if pt_row.shape[1] < self._pt_width:
            pt_row = torch.cat([pt_row, torch.zeros(1, self._pt_width - pt_row.shape[1], dtype=torch.int32)], dim=1)
        cpt_row = page_table[:, : S // self.block_size].contiguous()
        cos_t, sin_t = self.model._rope_tp_cos_sin_torch(0, S)

        # 1) Reference: existing TP=2 chunk forward
        self.model._reset_gdn_state_for_new_sequence()
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(toks, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=None, mesh_mapper=rep),
            self.model._chunk_token_buf,
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(torch.tensor([0], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=None, mesh_mapper=rep),
            self.model._chunk_start_idx_tensor,
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(pt_row, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=None, mesh_mapper=rep),
            self.model._chunk_full_page_table_buf,
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(cpt_row, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=None, mesh_mapper=rep),
            self.model._chunk_page_table_buf,
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(cos_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=None, mesh_mapper=rep),
            self.model._chunk_cos_buf,
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(sin_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=None, mesh_mapper=rep),
            self.model._chunk_sin_buf,
        )
        ref_out = self.model._forward_prefill_chunk_tp(
            self.model._chunk_token_buf,
            self.model._chunk_cos_buf,
            self.model._chunk_sin_buf,
            self.model._chunk_start_idx_tensor,
            self.model._chunk_full_page_table_buf,
            self.model._chunk_page_table_buf,
        )
        # TP=2 output is fractured [1,1,S,dim/2] per card -> cat along -1 for full [1,1,S,dim]
        ref_devs = _to_torch_devs(ref_out)
        ref_full = torch.cat(ref_devs, dim=-1)
        ttnn.deallocate(ref_out)

        # 2) Candidate PP=2: 2 lockstep steps (step 0 = Card 0 layers 0..31 -> handoff; step 1 = Card 1 layers 32..63)
        def _run_pp2_one_chunk(mf_flag: bool) -> torch.Tensor:
            self.reset_gdn_state()
            cos2 = torch.cat([cos_t, cos_t], dim=0).contiguous()
            sin2 = torch.cat([sin_t, sin_t], dim=0).contiguous()
            pt2 = torch.cat([pt_row, pt_row], dim=0).contiguous()
            cpt2 = torch.cat([cpt_row, cpt_row], dim=0).contiguous()
            csi2 = torch.zeros(2, dtype=torch.int32)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(toks, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=None, mesh_mapper=rep),
                self._tok_buf,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(csi2, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=None, mesh_mapper=sh0),
                self._csi_buf,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pt2, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=None, mesh_mapper=sh0),
                self._full_pt_buf,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(cpt2, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=None, mesh_mapper=sh0),
                self._chunk_pt_buf,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(cos2, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=None, mesh_mapper=sh0),
                self._cos_buf,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(sin2, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=None, mesh_mapper=sh0),
                self._sin_buf,
            )
            o0 = self._traced_step_body(mf=mf_flag)
            ttnn.deallocate(o0)
            self._zero_card1_gdn_state()
            o1 = self._traced_step_body(mf=False)
            cand_full = _to_torch_devs(o1)[1]  # Card 1 holds final layer-63 output!
            ttnn.deallocate(o1)
            return cand_full

        cand_full = _run_pp2_one_chunk(mustfail())
        wrong_full = _run_pp2_one_chunk(True)
        pcc_c = _pcc(cand_full, ref_full)
        pcc_w = _pcc(wrong_full, ref_full)
        if pcc_c < 0.990 or pcc_w > 0.5:
            raise RuntimeError(
                f"QWEN36_PP2_PREFILL self-test REFUSED (mustfail={mustfail()}): "
                f"pcc={pcc_c:.5f} wrong={pcc_w:.5f}"
            )
        logger.warning(
            f"QWEN36_PP2_PREFILL self-test pass (S={S}, {self.half} lockstep pairs): "
            f"pcc={pcc_c:.5f}; wrong-input pcc={pcc_w:.5f}"
        )

        # 3) Warm ALL post-trace eager sync/epilogue programs NOW (before any trace parks, #48536!)
        self.sync_gdn_to_tp2(sync_lo=True, sync_hi=True)
        self.sync_kv_to_tp2(page_table, [int(page_table[0, 0].item())])
        _dram = ttnn.DRAM_MEMORY_CONFIG
        _tmp_out = ttnn.from_torch(
            torch.zeros(1, 1, S, self.args.dim // 2, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram,
        )
        self._scatter_out_to_tp2(self._zero_h31, _tmp_out)
        ttnn.deallocate(_tmp_out)
        self.reset_gdn_state()
        ttnn.synchronize_device(mesh)
        self._selftested = True

    def capture_trace(self):
        """Capture the 32-layer lockstep trace after all eager programs have been compiled."""
        if not self._selftested:
            raise RuntimeError("QWEN36_PP2_PREFILL capture_trace called before prepare_and_selftest")
        mesh = self.mesh
        self.reset_gdn_state()
        ttnn.synchronize_device(mesh)
        self._trace_id = ttnn.begin_trace_capture(mesh, cq_id=0)
        self._trace_out = self._traced_step_body(mf=False)
        ttnn.end_trace_capture(mesh, self._trace_id, cq_id=0)
        ttnn.synchronize_device(mesh)
        log_engaged(self.half, self._grid_tuple)

    def _scatter_out_to_tp2(self, full_out, dst_frac):
        """Convert Card 1's final full hidden [1, 1, S, dim] into TP=2 fractured [1, 1, S, dim/2]."""
        S = self.chunk_size
        _dram = ttnn.DRAM_MEMORY_CONFIG
        g_out = _ag_async(full_out, 0, self.tt_ccl, self.args)
        h63_full = ttnn.slice(g_out, (1, 0, 0, 0), (2, 1, S, self.args.dim))
        ttnn.deallocate(g_out)
        half_d = self.args.dim // 2
        h_c0 = ttnn.slice(h63_full, (0, 0, 0, 0), (1, 1, S, half_d))
        h_c1 = ttnn.slice(h63_full, (0, 0, 0, half_d), (1, 1, S, self.args.dim))
        ttnn.deallocate(h63_full)
        m0 = ttnn.multiply(h_c0, self._is_card0, memory_config=_dram)
        ttnn.deallocate(h_c0)
        m1 = ttnn.multiply(h_c1, self._is_card1, memory_config=_dram)
        ttnn.deallocate(h_c1)
        frac = ttnn.add(m0, m1, memory_config=_dram)
        ttnn.deallocate(m0)
        ttnn.deallocate(m1)
        ttnn.copy(frac, dst_frac)
        ttnn.deallocate(frac)

    def _ag_pair_to_tp2(self, t_h0, t_h1, target_lo, target_hi, sync_lo: bool, sync_hi: bool):
        """Sync lockstep (Card0=lo, Card1=hi) half-tensors (h0, h1) into TP=2 (Card0=h0, Card1=h1) targets."""
        _dram = ttnn.DRAM_MEMORY_CONFIG
        # Gather t_h1 across devices -> [2, ...]: idx 0 is Card0's lo_h1 (needed on Card1!)
        # Gather t_h0 across devices -> [2, ...]: idx 1 is Card1's hi_h0 (needed on Card0!)
        if sync_lo and target_lo is not None:
            g1 = _ag_async(t_h1, 0, self.tt_ccl, self.args)
            lo_h1 = ttnn.slice(g1, [0] * len(g1.shape), [1] + [int(g1.shape[i]) for i in range(1, len(g1.shape))])
            ttnn.deallocate(g1)
            # Card 0 keeps t_h0 (lo_h0), Card 1 takes lo_h1
            s0 = ttnn.multiply(t_h0, self._mask0(t_h0), memory_config=_dram)
            s1 = ttnn.multiply(lo_h1, self._mask1(lo_h1), memory_config=_dram)
            ttnn.deallocate(lo_h1)
            comb = ttnn.add(s0, s1, memory_config=_dram)
            ttnn.deallocate(s0)
            ttnn.deallocate(s1)
            ttnn.copy(comb, target_lo)
            ttnn.deallocate(comb)
        if sync_hi and target_hi is not None:
            g0 = _ag_async(t_h0, 0, self.tt_ccl, self.args)
            hi_h0 = ttnn.slice(g0, [1] + [0] * (len(g0.shape) - 1), [2] + [int(g0.shape[i]) for i in range(1, len(g0.shape))])
            ttnn.deallocate(g0)
            # Card 0 takes hi_h0, Card 1 keeps t_h1 (hi_h1)
            s0 = ttnn.multiply(hi_h0, self._mask0(hi_h0), memory_config=_dram)
            ttnn.deallocate(hi_h0)
            s1 = ttnn.multiply(t_h1, self._mask1(t_h1), memory_config=_dram)
            comb = ttnn.add(s0, s1, memory_config=_dram)
            ttnn.deallocate(s0)
            ttnn.deallocate(s1)
            ttnn.copy(comb, target_hi)
            ttnn.deallocate(comb)

    def sync_gdn_to_tp2(self, sync_lo: bool = True, sync_hi: bool = True):
        """Sync PP=2 final GDN rec_state & conv_carry into TP=2 decode buffers (once per request, <1 ms)."""
        for p in self.pairs:
            if p.is_full_attention:
                continue
            g_lo = self.model.layers[p.idx_lo].attention
            g_hi = self.model.layers[p.idx_hi].attention
            self._ag_pair_to_tp2(p.rec_0, p.rec_1, g_lo.rec_state, g_hi.rec_state, sync_lo, sync_hi)
            self._ag_pair_to_tp2(p.conv_0, p.conv_1, g_lo.conv_carry, g_hi.conv_carry, sync_lo, sync_hi)

    def sync_kv_to_tp2(self, page_table: torch.Tensor, active_blocks: List[int]):
        """Copy the prompt's active KV blocks from PP=2 buffers into TP=2 decode paged_k/v caches (native bf8 AG)."""
        if not active_blocks:
            return
        _dram = ttnn.DRAM_MEMORY_CONFIG
        rep = ttnn.ReplicateTensorToMesh(self.mesh)
        pt_b = self._sync_pt_buf
        for blk in active_blocks:
            b = int(blk)
            pt_h = ttnn.from_torch(
                torch.tensor([[b]], dtype=torch.int32),
                dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=None, mesh_mapper=rep,
            )
            ttnn.copy_host_to_device_tensor(pt_h, pt_b)
            for p in self.pairs:
                if not p.is_full_attention:
                    continue
                a_lo = self.model.layers[p.idx_lo].attention
                a_hi = self.model.layers[p.idx_hi].attention
                for (pp0, pp1, dst_lo, dst_hi) in (
                    (p.pp_k0, p.pp_k1, a_lo.paged_k, a_hi.paged_k),
                    (p.pp_v0, p.pp_v1, a_lo.paged_v, a_hi.paged_v),
                ):
                    dt = dst_lo.dtype
                    # Slice single block [1, 2, block_size, 256]; keep in bf8_b for 2x lighter Ethernet AG!
                    s0 = ttnn.slice(pp0, (b, 0, 0, 0), (b + 1, pp0.shape[1], pp0.shape[2], pp0.shape[3]))
                    s1 = ttnn.slice(pp1, (b, 0, 0, 0), (b + 1, pp1.shape[1], pp1.shape[2], pp1.shape[3]))
                    s0_8 = ttnn.typecast(s0, ttnn.bfloat8_b) if dt != ttnn.bfloat8_b else s0
                    s1_8 = ttnn.typecast(s1, ttnn.bfloat8_b) if dt != ttnn.bfloat8_b else s1
                    if s0_8 is not s0:
                        ttnn.deallocate(s0)
                    if s1_8 is not s1:
                        ttnn.deallocate(s1)
                    # Move lo_h1 (Card0 -> Card1) and hi_h0 (Card1 -> Card0) in bf8_b
                    g1 = _ag_async(s1_8, 0, self.tt_ccl, self.args)
                    lo_h1 = ttnn.slice(g1, (0, 0, 0, 0), (1, g1.shape[1], g1.shape[2], g1.shape[3]))
                    ttnn.deallocate(g1)
                    m0 = ttnn.multiply(s0_8, self._is_card0_bf8, memory_config=_dram)
                    m1 = ttnn.multiply(lo_h1, self._is_card1_bf8, memory_config=_dram)
                    ttnn.deallocate(lo_h1)
                    c_lo = ttnn.add(m0, m1, memory_config=_dram)
                    ttnn.deallocate(m0)
                    ttnn.deallocate(m1)
                    if c_lo.dtype != dt:
                        c_lo_dt = ttnn.typecast(c_lo, dt)
                        ttnn.deallocate(c_lo)
                        c_lo = c_lo_dt
                    ttnn.experimental.paged_fill_cache(dst_lo, c_lo, pt_b, batch_idx=0)
                    ttnn.deallocate(c_lo)

                    g0 = _ag_async(s0_8, 0, self.tt_ccl, self.args)
                    hi_h0 = ttnn.slice(g0, (1, 0, 0, 0), (2, g0.shape[1], g0.shape[2], g0.shape[3]))
                    ttnn.deallocate(g0)
                    m0 = ttnn.multiply(hi_h0, self._is_card0_bf8, memory_config=_dram)
                    ttnn.deallocate(hi_h0)
                    m1 = ttnn.multiply(s1_8, self._is_card1_bf8, memory_config=_dram)
                    ttnn.deallocate(s0_8)
                    ttnn.deallocate(s1_8)
                    c_hi = ttnn.add(m0, m1, memory_config=_dram)
                    ttnn.deallocate(m0)
                    ttnn.deallocate(m1)
                    if c_hi.dtype != dt:
                        c_hi_dt = ttnn.typecast(c_hi, dt)
                        ttnn.deallocate(c_hi)
                        c_hi = c_hi_dt
                    ttnn.experimental.paged_fill_cache(dst_hi, c_hi, pt_b, batch_idx=0)
                    ttnn.deallocate(c_hi)

    def _build_chunk_pt_and_csi(self, page_table: torch.Tensor, cs: int, c_idx: int, num_full: int,
                                sparse_k: int, sparse_dense_tail: int):
        """Return (full_pt_row [1, pt_w], chunk_pt_row [1, 1], eff_csi: int) with optional block-sparse."""
        blk0 = cs // self.block_size
        pt_row = page_table[:, : self._pt_width].contiguous()
        if pt_row.shape[1] < self._pt_width:
            pt_row = torch.cat([pt_row, torch.zeros(1, self._pt_width - pt_row.shape[1], dtype=torch.int32)], dim=1)
        cpt_row = page_table[:, blk0 : blk0 + 1].contiguous()
        is_dense_tail = (c_idx >= num_full - sparse_dense_tail) if sparse_dense_tail > 0 else False
        if sparse_k > 0 and blk0 > sparse_k and not is_dense_tail and (sparse_k + 1) <= self._pt_width:
            local_k = max(2, (sparse_k * 3) // 4)
            land_k = max(0, sparse_k - 1 - local_k)
            loc_start = blk0 - local_k
            sel = [0]
            if land_k > 0 and loc_start > 1:
                mid_span = loc_start - 1
                for j in range(land_k):
                    idx = 1 + ((j * 2 + 1) * mid_span) // (2 * land_k)
                    if idx not in sel and idx < loc_start:
                        sel.append(idx)
            sel.extend(range(loc_start, blk0))
            eff_k = len(sel)
            sp = torch.zeros_like(pt_row)
            sp[:, :eff_k] = page_table[:, sel]
            sp[:, eff_k] = page_table[:, blk0]
            return sp, cpt_row, eff_k * self.block_size
        return pt_row, cpt_row, cs

    def run_traced_chunks(self, token_ids: torch.Tensor, page_table: torch.Tensor, replays: List[int],
                          reset: bool = True, sparse_k: int = 0, sparse_dense_tail: int = 1):
        """Execute N chunks in N+1 lockstep SIMD PP=2 steps, sync state to TP=2, and return fractured last hidden."""
        num_full = len(replays)
        if num_full == 0:
            return None
        mesh = self.mesh
        S = self.chunk_size
        rep = ttnn.ReplicateTensorToMesh(mesh)
        sh0 = ttnn.ShardTensorToMesh(mesh, dim=0)
        _dram = ttnn.DRAM_MEMORY_CONFIG

        if reset:
            self.reset_gdn_state()

        active_blocks = [int(page_table[0, cs // self.block_size].item()) for cs in replays]
        active_set = set(active_blocks)
        num_kv_blocks = next(int(p.pp_k0.shape[0]) for p in self.pairs if p.is_full_attention)
        dummy_blk = 0 if 0 not in active_set else next(
            (b for b in range(num_kv_blocks - 1, -1, -1) if b not in active_set), 0
        )
        zero_pt = torch.full((1, self._pt_width), dummy_blk, dtype=torch.int32)
        zero_cpt = torch.tensor([[dummy_blk]], dtype=torch.int32)
        cos0_dummy, sin0_dummy = self.model._rope_tp_cos_sin_torch(0, S)
        tok_dummy = torch.zeros(1, S, dtype=torch.int32)

        _host_refs = []
        _SYNC_EVERY = max(1, int(os.environ.get("QWEN36_PREFILL_SYNC_EVERY", "32").strip() or "32"))

        # N + 1 lockstep pipeline steps:
        #   step t (0..N): Card 0 runs chunk t (or dummy on t==N); Card 1 runs chunk t-1 (or dummy on t==0)
        _t_trace0 = time.perf_counter()
        _t_gdn_lo = 0.0
        for t in range(num_full + 1):
            if t < num_full:
                cs0 = replays[t]
                tok_t = token_ids[:, cs0 : cs0 + S].to(torch.int32)
                pt0, cpt0, csi0 = self._build_chunk_pt_and_csi(page_table, cs0, t, num_full, sparse_k, sparse_dense_tail)
                cos0, sin0 = self.model._rope_tp_cos_sin_torch(cs0, S)
            else:
                # Drain step: save Card 0's final layers 0..31 GDN state BEFORE dummy step clobbers it!
                ttnn.synchronize_device(mesh)
                _host_refs.clear()
                _tg0 = time.perf_counter()
                self.sync_gdn_to_tp2(sync_lo=True, sync_hi=False)
                ttnn.synchronize_device(mesh)
                _t_gdn_lo = time.perf_counter() - _tg0
                tok_t = tok_dummy
                pt0, cpt0, csi0 = zero_pt, zero_cpt, 0
                cos0, sin0 = cos0_dummy, sin0_dummy

            if t > 0:
                cs1 = replays[t - 1]
                pt1, cpt1, csi1 = self._build_chunk_pt_and_csi(page_table, cs1, t - 1, num_full, sparse_k, sparse_dense_tail)
                cos1, sin1 = self.model._rope_tp_cos_sin_torch(cs1, S)
            else:
                pt1, cpt1, csi1 = zero_pt, zero_cpt, 0
                cos1, sin1 = cos0_dummy, sin0_dummy

            tok_h = ttnn.from_torch(tok_t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=None, mesh_mapper=rep)
            csi_h = ttnn.from_torch(torch.tensor([csi0, csi1], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=None, mesh_mapper=sh0)
            pt_h = ttnn.from_torch(torch.cat([pt0, pt1], dim=0).contiguous(), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=None, mesh_mapper=sh0)
            cpt_h = ttnn.from_torch(torch.cat([cpt0, cpt1], dim=0).contiguous(), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=None, mesh_mapper=sh0)
            cos_h = ttnn.from_torch(torch.cat([cos0, cos1], dim=0).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=None, mesh_mapper=sh0)
            sin_h = ttnn.from_torch(torch.cat([sin0, sin1], dim=0).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=None, mesh_mapper=sh0)

            ttnn.copy_host_to_device_tensor(tok_h, self._tok_buf)
            ttnn.copy_host_to_device_tensor(csi_h, self._csi_buf)
            ttnn.copy_host_to_device_tensor(pt_h, self._full_pt_buf)
            ttnn.copy_host_to_device_tensor(cpt_h, self._chunk_pt_buf)
            ttnn.copy_host_to_device_tensor(cos_h, self._cos_buf)
            ttnn.copy_host_to_device_tensor(sin_h, self._sin_buf)
            _host_refs += [tok_h, csi_h, pt_h, cpt_h, cos_h, sin_h]

            ttnn.execute_trace(mesh, self._trace_id, cq_id=0, blocking=False)
            if t == 0:
                # Zero Card 1's dummy fill GDN state before real chunk 0 enters Card 1 at t=1
                self._zero_card1_gdn_state()
            elif t < num_full:
                # Card 1 just finished chunk t-1 (cs1). If it falls inside the MTP warm span
                # (only the last <=4 chunks of a prompt), scatter Card 1's output into
                # _chunked_trace_output and feed _mtp_warm_span_seg (zero overhead on earlier chunks).
                _mw = self.model._mtp_warm()
                if (
                    _mw is not None
                    and _mw.span
                    and _mw.req is not None
                    and _mw._span_targets(_mw.req["span"], cs1, S, S)
                ):
                    self._scatter_out_to_tp2(self._trace_out, self.model._chunked_trace_output)
                    self.model._mtp_warm_span_seg(self.model._chunked_trace_output, cs1, S)
            if (t + 1) % _SYNC_EVERY == 0:
                ttnn.synchronize_device(mesh)
                _host_refs.clear()

        ttnn.synchronize_device(mesh)
        _host_refs.clear()
        _t_trace = (time.perf_counter() - _t_trace0) - _t_gdn_lo

        # Sync Card 1's final layers 32..63 GDN state + all active KV blocks into TP=2 decode buffers
        _tg1 = time.perf_counter()
        self.sync_gdn_to_tp2(sync_lo=False, sync_hi=True)
        ttnn.synchronize_device(mesh)
        _t_gdn = _t_gdn_lo + (time.perf_counter() - _tg1)

        _tkv0 = time.perf_counter()
        self.sync_kv_to_tp2(page_table, active_blocks)
        ttnn.synchronize_device(mesh)
        _t_kv = time.perf_counter() - _tkv0

        # Convert Card 1's final full hidden [1, 1, S, dim] into TP=2 fractured [1, 1, S, dim/2]
        # matching self.model._chunked_trace_output so downstream norm/logits/MTP run unchanged!
        _tsc0 = time.perf_counter()
        self._scatter_out_to_tp2(self._trace_out, self.model._chunked_trace_output)
        ttnn.synchronize_device(mesh)
        _t_scat = time.perf_counter() - _tsc0
        logger.warning(
            f"QWEN36_PP2_PREFILL profile N={num_full}: "
            f"trace={_t_trace*1e3:.1f}ms ({_t_trace*1e3/(num_full+1):.1f}ms/step) "
            f"gdn_sync={_t_gdn*1e3:.1f}ms "
            f"kv_sync={_t_kv*1e3:.1f}ms ({_t_kv*1e3/max(1,len(active_blocks)):.2f}ms/blk) "
            f"scatter={_t_scat*1e3:.1f}ms"
        )
        return self.model._chunked_trace_output


def log_engaged(half_layers: int, grid_tuple):
    global _ENGAGED_LOGGED
    if not _ENGAGED_LOGGED:
        _ENGAGED_LOGGED = True
        logger.info(
            f"QWEN36_PP2_PREFILL engaged: {half_layers}-layer lockstep SIMD PP=2 prefill "
            f"(grid={grid_tuple} full-width linear, zero per-layer CCL, TP=2 decode handoff)"
        )
