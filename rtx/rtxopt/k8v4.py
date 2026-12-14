"""RTXOPT_K8V4: fp8 K + 4-bit V paged KV cache on vLLM 0.32's TRITON_ATTN int4 path (lever rtx-k8v4, 2026-11-08).

Rides on ``--kv-cache-dtype int4_per_token_head --attention-backend TRITON_ATTN``; with RTXOPT_K8V4 unset nothing is
hooked. Every full-attention layer (and the MTP layer) gets the same per-(slot, head) content, so the hybrid
allocator's page unification does not pad anything (the skip-layers pool collapse of the K4/V4 screen).

Content per (block, slot, kv head), D = head_dim = 256:
  [K e4m3fn bytes, D] [V nibbles, D/2: element 2p in the low nibble of byte p, 2p+1 in the high] [V meta]
  RTXOPT_K8V4=int4  V meta = 4 B fp32 scale with the 4-bit zero point in its low mantissa bits (vLLM
                    int4_per_token_head's V: single RHT, asymmetric per (token, head)). 388 B (fp8: 512, 1.32x pool)
  RTXOPT_K8V4=bfp4  V meta = D/16 exponent bytes: Tenstorrent bfp4_b along head_dim (shared exponent per 16 values,
                    sign-magnitude nibble, value = sign * mag * 2^(exp - 129)); no rotation. TT's own V tiles map
                    onto it bit for bit (only a re-layout on import). 400 B (1.28x pool)
K is stored without scale (k_scale 1.0, as the served fp8 FlashInfer cache), e4m3 decoded with integer ops (no Triton
fp8 types on sm_86).

Kernel: ``_attn_k8v4`` keeps ``_attn_packed``'s signature (vLLM's launcher, 2D/3D dispatch, reduce_segments and the
RTXOPT_KV4_3D wrapper are reused unchanged); the K side reads D fp8 bytes as two strided streams (even / odd dims)
against unrotated Q, the V side is the int4 nibble path (int4) or a full dequant (bfp4).
"""
from __future__ import annotations

import os
import time
from collections import Counter

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only reference use
    triton = None
    tl = None

VFMTS = {"int4": 0, "bfp4": 1}


def vfmt_from_env():
    v = os.environ.get("RTXOPT_K8V4", "").strip().lower()
    if v in ("", "0", "off"):
        return None
    if v in ("1", "on"):
        v = "int4"
    if v not in VFMTS:
        raise ValueError(f"RTXOPT_K8V4={v!r}: expected int4 or bfp4")
    return v


def content_bytes(D, vfmt):
    return D + D // 2 + (4 if vfmt == "int4" else D // 16)


# ------------------------------------------------------------------------------------------------------------------
# Torch quantisers (write path) and exact dequantisers (reference)
# ------------------------------------------------------------------------------------------------------------------

def _rht_signs(D, device):
    try:
        from vllm.v1.attention.ops.int4_per_token_head import _get_rht_signs
        return _get_rht_signs(D, 0, device)
    except Exception:  # noqa: BLE001  CPU tests without vLLM
        gen = torch.Generator(device="cpu")
        gen.manual_seed(0x9E3779B9)
        return (2.0 * torch.bernoulli(torch.full((D,), 0.5), generator=gen) - 1.0).to(device)


def _wht(x):
    d = x.shape[-1]
    h = 1
    while h < d:
        xv = x.reshape(*x.shape[:-1], d // (2 * h), 2, h)
        a, b = xv[..., 0, :], xv[..., 1, :]
        x = torch.stack([a + b, a - b], dim=-2).reshape(x.shape)
        h <<= 1
    return x


def rht(x, inverse=False):
    """vLLM single_rht for power-of-two D (unnormalised: H H = D I)."""
    s = _rht_signs(x.shape[-1], x.device)
    try:
        from vllm.v1.attention.ops.int4_per_token_head import single_rht
        return single_rht(x, inverse=inverse)
    except Exception:  # noqa: BLE001
        return _wht(x) * s if inverse else _wht(x * s)


def k_to_e4m3_bytes(k):
    return k.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)


def _pack_nibbles(lo, hi):
    return (lo.to(torch.uint8) & 0xF) | ((hi.to(torch.uint8) & 0xF) << 4)


def v_int4(v):
    """[N, H, D] -> (nibbles [N, H, D/2] u8, meta [N, H, 4] u8). vLLM int4_per_token_head V write."""
    x = rht(v.float()).to(v.dtype).float()
    lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    scale = ((hi - lo) / 15.0).clamp_min(1e-6)
    zp = torch.round(-lo / scale).clamp(0, 15)
    q = torch.round(x / scale + zp).clamp(0, 15).to(torch.int32)
    sbits = (scale.view(torch.int32) & -16) | zp.to(torch.int32)
    return _pack_nibbles(q[..., 0::2], q[..., 1::2]), sbits.view(torch.uint8)


def v_bfp4(v):
    """[N, H, D] -> (nibbles, exps [N, H, D/16] u8). Tenstorrent bfp4_b along D, round to nearest."""
    x = v.float()
    g = x.reshape(*x.shape[:-1], x.shape[-1] // 16, 16)
    mx = g.abs().amax(-1, keepdim=True)
    _, e = torch.frexp(mx)                                  # mx = m 2^e, m in [0.5, 1); e = 0 for mx = 0
    step = torch.ldexp(torch.ones_like(mx), e - 3)
    q = torch.round(g / step).clamp(-7, 7).to(torch.int32).reshape(x.shape)
    code = torch.where(q < 0, 8 - q, q)                     # sign bit 3, magnitude bits 0-2 (8 - q = 8 + |q|)
    eb = torch.where(mx > 0, e + 126, torch.zeros_like(e)).clamp(0, 255).to(torch.uint8).squeeze(-1)
    return _pack_nibbles(code[..., 0::2], code[..., 1::2]), eb


def quant_rows(k, v, vfmt):
    """k, v [N, H, D] (bf16/fp32) -> packed content rows [N, H, content_bytes] uint8."""
    kb = k_to_e4m3_bytes(k)
    nib, meta = v_int4(v) if vfmt == "int4" else v_bfp4(v)
    return torch.cat([kb, nib, meta], dim=-1).contiguous()


def dequant_rows(rows, vfmt, D):
    """Exact reference dequant -> (k, v) fp32 in the model frame."""
    kb = rows[..., :D].contiguous().view(torch.float8_e4m3fn).float()
    nib = rows[..., D:D + D // 2].to(torch.int32)
    lo, hi = nib & 0xF, (nib >> 4) & 0xF
    q = torch.stack([lo, hi], dim=-1).reshape(*nib.shape[:-1], D)
    meta = rows[..., D + D // 2:].contiguous()
    if vfmt == "int4":
        sbits = meta.view(torch.int32)
        zp = (sbits & 0xF).float()
        sc = (sbits & -16).view(torch.float32)
        vr = (q.float() - zp) * sc
        v = rht(vr, inverse=True) / D
    else:
        eb = meta.to(torch.int32).repeat_interleave(16, dim=-1)
        mag = (q & 7).float()
        sgn = torch.where((q & 8) != 0, -1.0, 1.0)
        v = sgn * mag * torch.pow(2.0, (eb - 129).float())
    return kb, v


# ------------------------------------------------------------------------------------------------------------------
# Triton kernels
# ------------------------------------------------------------------------------------------------------------------

if triton is not None:
    from vllm.v1.attention.ops.triton_attention_helpers import (  # noqa: E402
        apply_alibi_to_score,
        apply_softcap,
        cdiv_fn,
        compute_kv_seq_mask,
        compute_tile_loop_bounds,
        init_softmax_M,
        load_qq_bias_tile,
        resolve_seq_and_query_len,
        softmax_step,
        store_segm_reduce_scalars,
    )

    @triton.jit
    def _e4m3_f32(b):
        """uint8 e4m3fn byte -> fp32 (exact; NaN code ignored)."""
        bi = b.to(tl.int32)
        e = (bi >> 3) & 15
        m = bi & 7
        normal = (((e + 120) << 23) | (m << 20)).to(tl.float32, bitcast=True)
        sub = m.to(tl.float32) * 0.001953125
        mag = tl.where(e == 0, sub, normal)
        return tl.where((bi & 128) != 0, -mag, mag)

    @triton.jit
    def _bfp4_f32(code, eb):
        """4-bit sign-magnitude code + biased group exponent -> fp32 (exp >= 3; smaller groups decode as 0)."""
        mag = (code & 7).to(tl.float32)
        scale = (tl.maximum(eb - 2, 0) << 23).to(tl.float32, bitcast=True)
        val = mag * scale
        return tl.where((code & 8) != 0, -val, val)

    @triton.jit
    def _scatter_rows(ROWS, SLOT, CACHE, s_blk, s_slot, s_head, n_heads, BLOCK_SIZE: tl.constexpr,
                      C: tl.constexpr, CP: tl.constexpr):
        t = tl.program_id(0)
        h = tl.program_id(1)
        slot = tl.load(SLOT + t).to(tl.int64)
        if slot < 0:
            return
        blk = slot // BLOCK_SIZE
        off = slot % BLOCK_SIZE
        o = tl.arange(0, CP)
        msk = o < C
        r = tl.load(ROWS + (t * n_heads + h) * C + o, mask=msk)
        tl.store(CACHE + blk * s_blk + off * s_slot + h * s_head + o, r, mask=msk)

    @triton.jit
    def _attn_k8v4(
        output_ptr, segm_output_ptr, segm_max_ptr, segm_expsum_ptr, query_ptr, key_cache_ptr, value_cache_ptr,
        sink_ptr, block_tables_ptr, seq_lens_ptr, alibi_slopes_ptr, qq_bias_ptr, scale, out_scale, softcap,
        k_scale_cache_ptr, v_scale_cache_ptr,
        num_query_heads: tl.constexpr, num_queries_per_kv: tl.constexpr, block_table_stride: tl.int64,
        query_stride_0: tl.int64, query_stride_1: tl.int64, output_stride_0: tl.int64, output_stride_1: tl.int64,
        qq_bias_stride_0: tl.int64,
        BLOCK_SIZE: tl.constexpr, TILE_SIZE: tl.constexpr, HEAD_SIZE: tl.constexpr, HEAD_SIZE_PADDED: tl.constexpr,
        PACKED_HEAD_PADDED: tl.constexpr, USE_ALIBI_SLOPES: tl.constexpr, USE_ALIBI_SQRT: tl.constexpr,
        USE_QQ_BIAS: tl.constexpr, USE_SOFTCAP: tl.constexpr, USE_SINKS: tl.constexpr, SLIDING_WINDOW: tl.constexpr,
        USE_MM_PREFIX: tl.constexpr, MAX_MM_RANGES: tl.constexpr, mm_prefix_range_ptr,
        stride_k_cache_0: tl.int64, stride_k_cache_1: tl.int64, stride_k_cache_2: tl.int64,
        stride_k_cache_3: tl.constexpr,
        stride_v_cache_0: tl.int64, stride_v_cache_1: tl.int64, stride_v_cache_2: tl.int64,
        stride_v_cache_3: tl.constexpr,
        stride_ks_blk: tl.int64, stride_ks_slot: tl.int64, stride_ks_head: tl.int64,
        stride_vs_blk: tl.int64, stride_vs_slot: tl.int64, stride_vs_head: tl.int64,
        query_start_len_ptr, BLOCK_Q: tl.constexpr, num_seqs: tl.int32, BLOCK_M: tl.constexpr,
        NUM_SEGMENTS_PER_SEQ: tl.constexpr, USE_FP8: tl.constexpr, IS_3D: tl.constexpr,
        PACKING_FACTOR: tl.constexpr,
        V_FMT: tl.constexpr = 0,
        FP8_MIN: tl.constexpr = -448.0, FP8_MAX: tl.constexpr = 448.0,
    ):
        # v_scale_cache_ptr is an fp32 view of the V meta (strides in fp32 units); bfp4 reads its bytes.
        q_block_global_idx = tl.program_id(0)
        kv_head_idx = tl.program_id(1)
        segm_idx = tl.program_id(2) if IS_3D else 0
        (seq_idx, q_block_local_idx, cur_batch_in_all_start_index, cur_batch_query_len,
         seq_len) = resolve_seq_and_query_len(query_start_len_ptr, seq_lens_ptr, q_block_global_idx, num_seqs,
                                              BLOCK_Q)
        if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
            return
        if IS_3D:
            tiles_per_segment = cdiv_fn(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE)
            if segm_idx * tiles_per_segment * TILE_SIZE >= seq_len:
                return
        else:
            tiles_per_segment = 0

        offs_m = tl.arange(0, BLOCK_M)
        offs_t = tl.arange(0, TILE_SIZE)
        query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv
        query_offset_0 = cur_batch_in_all_start_index + query_pos
        query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
        query_mask_0 = tl.where(query_pos < cur_batch_query_len, 1, 0).to(tl.int1)
        query_mask_1 = tl.where(query_offset_1 < num_query_heads, 1, 0).to(tl.int1)

        packed_offs = tl.arange(0, PACKED_HEAD_PADDED)
        offs_s0 = packed_offs * 2
        offs_s1 = packed_offs * 2 + 1
        mask_s0 = tl.where(offs_s0 < HEAD_SIZE, 1, 0).to(tl.int1)
        mask_s1 = tl.where(offs_s1 < HEAD_SIZE, 1, 0).to(tl.int1)
        packed_dim_mask = tl.where(packed_offs < HEAD_SIZE // 2, 1, 0).to(tl.int1)
        q_base = query_offset_0[:, None] * query_stride_0 + query_offset_1[:, None] * query_stride_1
        q_mask = query_mask_0[:, None] & query_mask_1[:, None]
        Q_s0 = tl.load(query_ptr + q_base + offs_s0[None, :], mask=mask_s0[None, :] & q_mask,
                       other=0.0).to(tl.float32)
        Q_s1 = tl.load(query_ptr + q_base + offs_s1[None, :], mask=mask_s1[None, :] & q_mask,
                       other=0.0).to(tl.float32)

        block_table_offset = seq_idx * block_table_stride
        M = init_softmax_M(sink_ptr, query_offset_1, query_mask_1, segm_idx, BLOCK_M, USE_SINKS, IS_3D)
        L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
        acc_s0 = tl.zeros([BLOCK_M, PACKED_HEAD_PADDED], dtype=tl.float32)
        acc_s1 = tl.zeros([BLOCK_M, PACKED_HEAD_PADDED], dtype=tl.float32)
        context_len = seq_len - cur_batch_query_len
        if USE_ALIBI_SLOPES:
            alibi_slope = tl.load(alibi_slopes_ptr + query_offset_1, mask=query_mask_1, other=0.0)
        if USE_QQ_BIAS:
            qq_bias_row_ptrs = qq_bias_ptr + query_pos[:, None] * qq_bias_stride_0
        loop_lo, loop_hi, max_seq_prefix_len = compute_tile_loop_bounds(
            context_len, seq_len, cur_batch_query_len, q_block_local_idx, segm_idx, tiles_per_segment, TILE_SIZE,
            BLOCK_M, BLOCK_Q, num_queries_per_kv, SLIDING_WINDOW, USE_MM_PREFIX, IS_3D)

        vmeta_u8 = v_scale_cache_ptr.to(tl.pointer_type(tl.uint8))
        for j in range(loop_lo, loop_hi):
            seq_offset = j * TILE_SIZE + offs_t
            tile_mask = seq_offset < max_seq_prefix_len
            physical_block_idx = tl.load(block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE).to(tl.int64)
            slot_in_blk = seq_offset % BLOCK_SIZE

            # K: D e4m3 bytes, even / odd streams [D/2, TILE]
            k_base = (physical_block_idx[None, :] * stride_k_cache_0 + kv_head_idx * stride_k_cache_2
                      + slot_in_blk[None, :] * stride_k_cache_1)
            kmask = packed_dim_mask[:, None] & tile_mask[None, :]
            K_s0 = _e4m3_f32(tl.load(key_cache_ptr + k_base + offs_s0[:, None] * stride_k_cache_3, mask=kmask,
                                     other=0))
            K_s1 = _e4m3_f32(tl.load(key_cache_ptr + k_base + offs_s1[:, None] * stride_k_cache_3, mask=kmask,
                                     other=0))

            v_off = (physical_block_idx[:, None] * stride_v_cache_0 + kv_head_idx * stride_v_cache_2
                     + packed_offs[None, :] * stride_v_cache_3 + slot_in_blk[:, None] * stride_v_cache_1)
            V_packed = tl.load(value_cache_ptr + v_off, mask=packed_dim_mask[None, :] & tile_mask[:, None], other=0)
            V_lo = V_packed & 0xF
            V_hi = (V_packed >> 4) & 0xF
            vs_idx = (physical_block_idx * stride_vs_blk + slot_in_blk * stride_vs_slot
                      + kv_head_idx * stride_vs_head)

            query_abs_pos = context_len + query_pos[:, None]
            seq_mask = compute_kv_seq_mask(query_abs_pos, seq_offset, seq_idx, seq_len, mm_prefix_range_ptr,
                                           SLIDING_WINDOW, USE_MM_PREFIX, MAX_MM_RANGES)
            S = (tl.dot(Q_s0, K_s0) + tl.dot(Q_s1, K_s1)) * scale
            if USE_SOFTCAP:
                S = apply_softcap(S, softcap)
            S = tl.where(query_mask_1[:, None] & query_mask_0[:, None] & seq_mask, S, float("-inf"))
            if USE_ALIBI_SLOPES:
                S = apply_alibi_to_score(S, alibi_slope, seq_offset, context_len, query_pos, USE_ALIBI_SQRT)
            if USE_QQ_BIAS:
                S += load_qq_bias_tile(qq_bias_row_ptrs, seq_offset, context_len, qq_bias_stride_0)
            M, L, P, alpha = softmax_step(S, M, L)
            acc_s0 = acc_s0 * alpha[:, None]
            acc_s1 = acc_s1 * alpha[:, None]

            if V_FMT == 0:
                vs_raw = tl.load(v_scale_cache_ptr + vs_idx, mask=tile_mask, other=0)
                vs_bits = vs_raw.to(tl.int32, bitcast=True)
                v_zp = (vs_bits & 0xF).to(tl.float32)
                v_sc = (vs_bits & -16).to(tl.float32, bitcast=True)
                V_s0 = V_lo.to(tl.float32)
                V_s1 = V_hi.to(tl.float32)
                if SLIDING_WINDOW:
                    qpos_lo = q_block_local_idx * BLOCK_Q
                    sw_mask = (context_len + qpos_lo - seq_offset) < SLIDING_WINDOW
                    V_s0 = tl.where(sw_mask[:, None], V_s0, 0.0)
                    V_s1 = tl.where(sw_mask[:, None], V_s1, 0.0)
                P_v = (P * v_sc[None, :]).to(tl.float32)
                Pv_zp_sum = tl.sum(P_v * v_zp[None, :], axis=1)
                acc_s0 += tl.dot(P_v, V_s0) - Pv_zp_sum[:, None]
                acc_s1 += tl.dot(P_v, V_s1) - Pv_zp_sum[:, None]
            else:
                # group g = dim // 16 = packed_offs // 8 for both streams
                eb = tl.load(vmeta_u8 + vs_idx[:, None] * 4 + (packed_offs // 8)[None, :],
                             mask=packed_dim_mask[None, :] & tile_mask[:, None], other=0).to(tl.int32)
                V_s0 = _bfp4_f32(V_lo.to(tl.int32), eb)
                V_s1 = _bfp4_f32(V_hi.to(tl.int32), eb)
                if SLIDING_WINDOW:
                    qpos_lo = q_block_local_idx * BLOCK_Q
                    sw_mask = (context_len + qpos_lo - seq_offset) < SLIDING_WINDOW
                    V_s0 = tl.where(sw_mask[:, None], V_s0, 0.0)
                    V_s1 = tl.where(sw_mask[:, None], V_s1, 0.0)
                acc_s0 += tl.dot(P.to(tl.float32), V_s0)
                acc_s1 += tl.dot(P.to(tl.float32), V_s1)

        out_mask = query_mask_0[:, None] & query_mask_1[:, None]
        if IS_3D:
            segm_base = (query_offset_0[:, None].to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
                         + query_offset_1[:, None] * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
                         + segm_idx * HEAD_SIZE_PADDED)
            tl.store(segm_output_ptr + segm_base + offs_s0[None, :], acc_s0, mask=mask_s0[None, :] & out_mask)
            tl.store(segm_output_ptr + segm_base + offs_s1[None, :], acc_s1, mask=mask_s1[None, :] & out_mask)
            store_segm_reduce_scalars(segm_max_ptr, segm_expsum_ptr, query_offset_0, query_offset_1, segm_idx, M, L,
                                      query_mask_0, query_mask_1, num_query_heads, NUM_SEGMENTS_PER_SEQ)
        else:
            acc_s0 = acc_s0 / L[:, None]
            acc_s1 = acc_s1 / L[:, None]
            if USE_FP8:
                out_s = tl.load(out_scale)
                acc_s0 = tl.clamp(acc_s0 * out_s, FP8_MIN, FP8_MAX)
                acc_s1 = tl.clamp(acc_s1 * out_s, FP8_MIN, FP8_MAX)
            out_base = query_offset_0[:, None] * output_stride_0 + query_offset_1[:, None] * output_stride_1
            tl.store(output_ptr + out_base + offs_s0[None, :], acc_s0, mask=mask_s0[None, :] & out_mask)
            tl.store(output_ptr + out_base + offs_s1[None, :], acc_s1, mask=mask_s1[None, :] & out_mask)


if triton is not None:
    sys_path_added = os.path.dirname(os.path.abspath(__file__))
    import sys as _sys
    if sys_path_added not in _sys.path:
        _sys.path.insert(0, sys_path_added)
    import attn_splitkv as _sk  # noqa: E402  (_e4m3_to_bf16 / _mm / _attn_merge / workspace; same sm_86 tricks)

    @triton.jit
    def _rne(x):
        """round half to even for |x| < 2^22 (fp32)."""
        big = 12582912.0
        return tl.where(x >= 0, (x + big) - big, -((-x + big) - big))

    @triton.jit
    def _f32_to_e4m3(x):
        """fp32 -> e4m3fn byte, round to nearest even, saturating at +-448 (torch .to(float8_e4m3fn) after clamp)."""
        sgn = tl.where(x < 0, 128, 0)
        a = tl.minimum(tl.abs(x), 448.0)
        bits = a.to(tl.int32, bitcast=True)
        lsb = (bits >> 20) & 1
        rb = bits + 0x7FFFF + lsb
        e = (rb >> 23) - 120
        normal = (e << 3) | ((rb >> 20) & 7)
        sub = _rne(a * 512.0).to(tl.int32)                  # a / 2^-9, 0..8 (8 = smallest normal, code 0x08)
        code = tl.where(a < 0.015625, sub, normal)
        return (code | sgn).to(tl.uint8)

    @triton.jit
    def _write_k8b4(Kp, Vp, SLOT, CACHE, sk_t, sk_h, sv_t, sv_h, s_blk, s_slot, s_head,
                    BLOCK_SIZE: tl.constexpr, D: tl.constexpr):
        t = tl.program_id(0)
        h = tl.program_id(1)
        slot = tl.load(SLOT + t).to(tl.int64)
        if slot < 0:
            return
        base = CACHE + (slot // BLOCK_SIZE) * s_blk + (slot % BLOCK_SIZE) * s_slot + h * s_head
        d = tl.arange(0, D)
        k = tl.load(Kp + t.to(tl.int64) * sk_t + h * sk_h + d).to(tl.float32)
        tl.store(base + d, _f32_to_e4m3(k))
        G: tl.constexpr = D // 16
        g = tl.arange(0, G)
        j = tl.arange(0, 8)
        dv = g[:, None] * 16 + j[None, :] * 2                 # even dims of each 16-group, [G, 8]
        vp = Vp + t.to(tl.int64) * sv_t + h * sv_h
        ve = tl.load(vp + dv).to(tl.float32)
        vo = tl.load(vp + dv + 1).to(tl.float32)
        mx = tl.maximum(tl.max(tl.abs(ve), 1), tl.max(tl.abs(vo), 1))     # [G]
        ebf = (mx.to(tl.int32, bitcast=True) >> 23) & 0xFF                  # frexp e = ebf - 126 (normal mx)
        inv = ((256 - ebf) << 23).to(tl.float32, bitcast=True)            # 1 / step = 2^(129 - ebf)
        qe = tl.minimum(tl.maximum(_rne(ve * inv[:, None]), -7.0), 7.0).to(tl.int32)
        qo = tl.minimum(tl.maximum(_rne(vo * inv[:, None]), -7.0), 7.0).to(tl.int32)
        ce = tl.where(qe < 0, 8 - qe, qe)
        co = tl.where(qo < 0, 8 - qo, qo)
        tl.store(base + D + g[:, None] * 8 + j[None, :], (ce | (co << 4)).to(tl.uint8))
        tl.store(base + D + D // 2 + g, tl.where(mx > 0, ebf, 0).to(tl.uint8))

    @triton.jit
    def _bfp4_to_bf16(code, eb):
        mag = (code & 7).to(tl.float32)
        val = mag * (tl.maximum(eb - 2, 0) << 23).to(tl.float32, bitcast=True)
        return tl.where((code & 8) != 0, -val, val).to(tl.bfloat16)

    @triton.jit
    def _load_bfp4_vec(C, off, kin, D: tl.constexpr, BN: tl.constexpr):
        # Contiguous 128-byte nibble load, then register expansion; 16 exponent
        # bytes loaded once per token and broadcast over each group of 16 dims.
        j = tl.arange(0, D // 2)
        packed = tl.load(C + off[:, None] + D + j[None, :], mask=kin[:, None], other=0)
        code = tl.interleave(packed & 15, packed >> 4).to(tl.int32)
        g = tl.arange(0, D // 16)
        eb = tl.load(C + off[:, None] + D + D // 2 + g[None, :], mask=kin[:, None], other=0)
        eb = tl.broadcast_to(eb[:, :, None], (BN, D // 16, 16)).reshape(BN, D).to(tl.int32)
        return _bfp4_to_bf16(code, eb)

    @triton.jit
    def _attn_split_k8b4(Q, C, BT, SEQ, WO, WML,
                         sq_t, sq_h, s_blk, s_head, s_tok, s_bt,
                         qk_scale, nsplit, min_chunk,
                         QLEN: tl.constexpr, G: tl.constexpr, ROWS: tl.constexpr, D: tl.constexpr,
                         PAGE: tl.constexpr, BLOCK_N: tl.constexpr, WS_R: tl.constexpr,
                         ADAPTIVE: tl.constexpr = False, VECTOR_V: tl.constexpr = False,
                         WIDE_VERIFY: tl.constexpr = False):
        """attn_splitkv._attn_split on the K8/V4-bfp4 content: K e4m3 at [0, D), V nibbles at [D, 1.5 D), V group
        exponents at [1.5 D, 1.5 D + D/16)."""
        b = tl.program_id(0)
        sp = tl.program_id(1)
        hk = tl.program_id(2)
        nkv = tl.num_programs(2)
        L = tl.load(SEQ + b)
        if ADAPTIVE:
            # Partition *tiles*, not rounded equal-length chunks. Every active
            # CTA gets work, even near a tile/split boundary. L stays on device.
            nt = tl.cdiv(L, BLOCK_N)
            ns = tl.minimum(tl.maximum(nt, 1), nsplit)
            active = sp < ns
            start = tl.where(active, (sp * nt // ns) * BLOCK_N, 0)
            end = tl.where(active, tl.minimum(L, ((sp + 1) * nt // ns) * BLOCK_N), 0)
        else:
            ns = tl.minimum(tl.maximum(tl.cdiv(L, min_chunk), 1), nsplit)
            active = sp < ns
            chunk = tl.cdiv(tl.cdiv(L, ns), BLOCK_N) * BLOCK_N
            start = tl.where(active, sp * chunk, 0)
            end = tl.where(active, tl.minimum(L, start + chunk), 0)
        r = tl.arange(0, ROWS)
        t = r // G
        rok = (r < QLEN * G) & active
        d = tl.arange(0, D)
        q_off = (b * QLEN + t).to(tl.int64) * sq_t + (hk * G + r % G) * sq_h
        q = tl.load(Q + q_off[:, None] + d[None, :], mask=rok[:, None], other=0.0)
        lim = L - QLEN + t
        m_i = tl.full([ROWS], float("-inf"), tl.float32)
        l_i = tl.zeros([ROWS], tl.float32)
        acc = tl.zeros([ROWS, D], tl.float32)
        bt_row = BT + b.to(tl.int64) * s_bt
        head_off = hk.to(tl.int64) * s_head
        vb = D + d // 2
        vsh = (d & 1) * 4
        ve = D + D // 2 + d // 16
        for n0 in range(start, end, BLOCK_N):
            pos = n0 + tl.arange(0, BLOCK_N)
            kin = pos < end
            if PAGE % BLOCK_N == 0:
                pg = tl.load(bt_row + n0 // PAGE).to(tl.int64)
                t_off = pg * s_blk + head_off + (pos - (n0 // PAGE) * PAGE).to(tl.int64) * s_tok
            elif WIDE_VERIFY and PAGE >= BLOCK_N:
                # Even a 1072-token page can touch at most two physical pages
                # per tile. Resolve their bases once for the whole CTA.
                logical = n0 // PAGE
                offset = n0 - logical * PAGE
                boundary = PAGE - offset
                first = tl.load(bt_row + logical).to(tl.int64)
                cross = (boundary < BLOCK_N) & (n0 + boundary < end)
                second = tl.load(bt_row + logical + 1, mask=cross, other=0).to(tl.int64)
                lane = tl.arange(0, BLOCK_N)
                base = tl.where(lane < boundary, first * s_blk + offset.to(tl.int64) * s_tok,
                                second * s_blk - boundary.to(tl.int64) * s_tok)
                t_off = base + head_off + lane.to(tl.int64) * s_tok
            else:
                pg = tl.load(bt_row + pos // PAGE, mask=kin, other=0).to(tl.int64)
                t_off = pg * s_blk + head_off + (pos % PAGE).to(tl.int64) * s_tok
            k = _sk._e4m3_to_bf16(tl.load(C + t_off[:, None] + d[None, :], mask=kin[:, None], other=0))
            s = _sk._mm(q, tl.trans(k)) * qk_scale
            ok = kin[None, :] & (pos[None, :] <= lim[:, None])
            s = tl.where(ok, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m_i - m_use)
            p = tl.exp2(s - m_use[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            if VECTOR_V:
                v = _load_bfp4_vec(C, t_off, kin, D, BLOCK_N)
            else:
                byte = tl.load(C + t_off[:, None] + vb[None, :], mask=kin[:, None], other=0).to(tl.int32)
                eb = tl.load(C + t_off[:, None] + ve[None, :], mask=kin[:, None], other=0).to(tl.int32)
                v = _bfp4_to_bf16((byte >> vsh[None, :]) & 15, eb)
            acc = acc * alpha[:, None] + _sk._mm(p.to(tl.bfloat16), v)
            m_i = m_new
        w = ((b * nsplit + sp) * nkv + hk).to(tl.int64)
        tl.store(WO + w * (WS_R * D) + r[:, None] * D + d[None, :], acc, mask=rok[:, None])
        tl.store(WML + w * (2 * WS_R) + r, m_i, mask=rok)
        tl.store(WML + w * (2 * WS_R) + WS_R + r, l_i, mask=rok)


    @triton.jit
    def _merge_k8b4_parallel(O, WO, WML, SEQ, so_t, so_h, nsplit, min_chunk,
                            QLEN: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                            WS_R: tl.constexpr, NS: tl.constexpr, BD: tl.constexpr,
                            BLOCK_N: tl.constexpr, ADAPTIVE: tl.constexpr):
        # One reduction across all splits instead of a serial SB=16 loop.
        # D tiles expose merge parallelism at B1 without loading other rows.
        b = tl.program_id(0)
        r = tl.program_id(1) // (D // BD)
        dt = tl.program_id(1) % (D // BD)
        hk = tl.program_id(2)
        nkv = tl.num_programs(2)
        L = tl.load(SEQ + b)
        if ADAPTIVE:
            ns = tl.minimum(tl.maximum(tl.cdiv(L, BLOCK_N), 1), nsplit)
        else:
            ns = tl.minimum(tl.maximum(tl.cdiv(L, min_chunk), 1), nsplit)
        si = tl.arange(0, NS)
        d = dt * BD + tl.arange(0, BD)
        w = ((b * nsplit + si) * nkv + hk).to(tl.int64)
        m = tl.load(WML + w * (2 * WS_R) + r, mask=si < ns, other=float("-inf"))
        lv = tl.load(WML + w * (2 * WS_R) + WS_R + r, mask=si < ns, other=0.)
        mx = tl.max(m, 0)
        mx = tl.where(mx == float("-inf"), 0., mx)
        wt = tl.exp2(m - mx)
        den = tl.sum(lv * wt, 0)
        o = tl.load(WO + w[:, None] * (WS_R * D) + r * D + d[None, :],
                    mask=si[:, None] < ns, other=0.)
        acc = tl.sum(o * wt[:, None], 0)
        val = tl.where(den > 0., acc / tl.where(den > 0., den, 1.), 0.)
        dst = (b * QLEN + r // G).to(tl.int64) * so_t + (hk * G + r % G) * so_h
        tl.store(O + dst + d, val.to(O.dtype.element_ty))


if triton is not None:

    @triton.jit
    def _gather_k8b4(C, BT, SEQ, CUK, KO, VO, s_blk, s_head, s_tok, s_bt, so_t, so_h,
                     PAGE: tl.constexpr, D: tl.constexpr, BLOCK_T: tl.constexpr):
        """paged K8/V4-bfp4 -> contiguous bf16 K, V [sum(seq_lens), H, D] at cu_seqlens_k offsets (prefill)."""
        b = tl.program_id(0)
        tb = tl.program_id(1)
        h = tl.program_id(2)
        L = tl.load(SEQ + b)
        t = tb * BLOCK_T + tl.arange(0, BLOCK_T)
        ok = t < L
        if tb * BLOCK_T >= L:
            return
        pg = tl.load(BT + b.to(tl.int64) * s_bt + t // PAGE, mask=ok, other=0).to(tl.int64)
        off = pg * s_blk + h * s_head + (t % PAGE).to(tl.int64) * s_tok
        d = tl.arange(0, D)
        k = _sk._e4m3_to_bf16(tl.load(C + off[:, None] + d[None, :], mask=ok[:, None], other=0))
        byte = tl.load(C + off[:, None] + (D + d // 2)[None, :], mask=ok[:, None], other=0).to(tl.int32)
        eb = tl.load(C + off[:, None] + (D + D // 2 + d // 16)[None, :], mask=ok[:, None], other=0).to(tl.int32)
        v = _bfp4_to_bf16((byte >> ((d & 1) * 4)[None, :]) & 15, eb)
        row = (tl.load(CUK + b).to(tl.int64) + t) * so_t + h * so_h
        tl.store(KO + row[:, None] + d[None, :], k, mask=ok[:, None])
        tl.store(VO + row[:, None] + d[None, :], v, mask=ok[:, None])


PREFILL_CAP = int(os.environ.get("RTXOPT_K8V4_PREFILL_CAP", "65536"))  # max context tokens gathered per FA2 call


class _K8V4Trace:
    """Process-local Python dispatch counts, across all attention layers.

    FULL CUDA graph replays never execute Python: fast counts cover eager/piecewise
    calls (and graph capture), not the fast kernels executed by FULL replays.
    """

    @classmethod
    def from_env(cls):
        return cls() if os.environ.get("RTXOPT_K8V4_TRACE", "0") == "1" else None

    def __init__(self):
        self.counts = Counter()
        self.signatures = Counter()
        self.first_fallbacks = 0
        self.last = float("-inf")

    def record(self, path):
        self.counts[path] += 1
        now = time.monotonic()
        if now - self.last >= 5:
            c = self.counts
            print(f"K8V4_TRACE pid={os.getpid()} t={time.time():.3f} "
                  f"fast={c['fast']} fallback={c['fallback']} "
                  f"fb_mixsplit_only={c['fb_mixsplit_only']} fb_fa2={c['fb_fa2']} "
                  f"packed={c['packed']} top={self.signatures.most_common(5)!r} layers=all", flush=True)
            self.counts.clear()
            self.signatures.clear()
            self.last = now

    def fallback(self, q, maxq, cq, sk, split_decode, cap):
        qlens = [b - a for a, b in zip(cq, cq[1:])]
        # Mirror only the host grouping decisions, using the existing lists. This
        # keeps bookkeeping out of the default-off gather/FA2 loop entirely.
        ran_fa2 = False
        i = 0
        while i < len(sk):
            if split_decode and 0 <= qlens[i] <= 4:
                i += 1
                continue
            j, total = i + 1, sk[i]
            while j < len(sk) and total + sk[j] <= cap:
                if split_decode and qlens[j] <= 4:
                    break
                total += sk[j]
                j += 1
            ran_fa2 |= cq[j] > cq[i] and total > 0
            i = j
        # Bucket upper bound in 4096-token units; zero context has bucket zero.
        signature = (len(sk), tuple(sorted(set(qlens))[:8]), maxq, (max(sk, default=0) + 4095) // 4096)
        self.signatures[signature] += 1
        self.counts['fb_fa2' if ran_fa2 else 'fb_mixsplit_only'] += 1
        if self.first_fallbacks < 16:
            self.first_fallbacks += 1
            print(f"K8V4_FB pid={os.getpid()} t={time.time():.3f} Q={q.shape[0]} maxq={maxq} "
                  f"qlens={qlens[:16]} kv_lens={sk[:16]}", flush=True)
        self.record('fallback')


def prefill_k8b4(q, key_cache, out, *, cu_seqlens_q, max_seqlen_q, seqused_k, max_seqlen_k, block_table,
                 softmax_scale, cap=None, split_decode=False, trace=None, **_):
    """Any batch (prefill chunks, mixed): dequant-gather each request's context to bf16, then vLLM's FA2 varlen
    (causal, bottom-right aligned: query i of a request sees keys <= L - q_len + i).

    The gather is transient memory that vLLM's profiling never sees (1 KiB per context token per KV head at D=256),
    so requests are processed in groups whose summed context stays <= cap tokens (RTXOPT_K8V4_PREFILL_CAP, default
    65536 = 64 MiB per KV head); a single request longer than cap is gathered alone. Review 2026-11-09 (MED): an
    ungrouped gather of 7 x 64k sessions + a prefill chunk is ~460 MiB at GMU 0.845.

    split_decode (RTXOPT_K8V4_MIXSPLIT, default off) sends contiguous runs with the same actual query length
    1..4 through split-KV. Only longer queries gather; zero-query padding is skipped. This still has the two
    existing metadata host syncs and is intended for eager attention in mixed/non-uniform steps, not capture.
    max_seqlen_q may be an upper bound after draft rejection; use the actual cu_seqlens_q differences."""
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    cap = PREFILL_CAP if cap is None else cap
    H, D = key_cache.shape[2], key_cache.shape[3]
    sk = seqused_k.tolist()                                          # host sync: non-uniform steps only
    cq = cu_seqlens_q.tolist()
    nseq = len(sk)
    BLOCK_T = 32
    i0 = 0
    while i0 < nseq:
        ql = cq[i0 + 1] - cq[i0]
        if split_decode and ql == 0:
            i0 += 1
            continue
        if split_decode and 1 <= ql <= 4:
            i1 = i0 + 1
            while i1 < nseq and cq[i1 + 1] - cq[i1] == ql:
                i1 += 1
            splitkv_k8b4(q[cq[i0]:cq[i1]], key_cache, block_table[i0:i1], seqused_k[i0:i1],
                         out[cq[i0]:cq[i1]], nd=i1 - i0, q_len=ql, sm_scale=softmax_scale)
            i0 = i1
            continue
        i1, tot = i0 + 1, sk[i0]
        while i1 < nseq and tot + sk[i1] <= cap:
            if split_decode and cq[i1 + 1] - cq[i1] <= 4:
                break
            tot += sk[i1]
            i1 += 1
        if cq[i1] > cq[i0] and tot > 0:
            sku = seqused_k[i0:i1]
            cuk = torch.zeros(i1 - i0 + 1, dtype=torch.int32, device=q.device)
            torch.cumsum(sku, 0, out=cuk[1:])
            ko = torch.empty(tot, H, D, dtype=q.dtype, device=q.device)
            vo = torch.empty_like(ko)
            mk = max(sk[i0:i1])
            _gather_k8b4[(i1 - i0, triton.cdiv(mk, BLOCK_T), H)](
                key_cache, block_table[i0:i1], sku, cuk, ko, vo, key_cache.stride(0), key_cache.stride(2),
                key_cache.stride(1), block_table.stride(0), ko.stride(0), ko.stride(1), PAGE=key_cache.shape[1],
                D=D, BLOCK_T=BLOCK_T, num_warps=4)
            cuq = (cu_seqlens_q[i0:i1 + 1] - cq[i0]).to(torch.int32)
            mq = max(cq[j + 1] - cq[j] for j in range(i0, i1))
            flash_attn_varlen_func(q[cq[i0]:cq[i1]], ko, vo, mq, cuq, mk, cu_seqlens_k=cuk,
                                   softmax_scale=softmax_scale, causal=True, out=out[cq[i0]:cq[i1]], fa_version=2)
        i0 = i1
    if trace is not None:
        trace.fallback(q, max_seqlen_q, cq, sk, split_decode, cap)
    return out


def write_fused(key, value, key_cache, slot_mapping):
    """bfp4 only: one Triton kernel per call (fp8 K + bfp4 V + exponents), byte-equal to quant_rows."""
    N, H, D = key.shape
    _write_k8b4[(N, H)](key, value, slot_mapping, key_cache, key.stride(0), key.stride(1), value.stride(0),
                        value.stride(1), key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
                        BLOCK_SIZE=key_cache.shape[1], D=D)


_WS = {}


# Split geometry for the served verify/draft calls (A/B knobs; defaults = the 11-09 ship). At B1 4k, MINCHUNK 512 gives
# only ceil(4096/512) = 8 CTAs (w7 profile: 66 us/call vs FlashInfer's ~28 us), so smaller chunks are the first lever.
CTAS = int(os.environ.get("RTXOPT_K8V4_CTAS", "128"))
MINCHUNK = int(os.environ.get("RTXOPT_K8V4_MINCHUNK", "512"))
ADAPTIVE = os.environ.get("RTXOPT_K8V4_ADAPTIVE", "0") == "1"
VECTOR_V = os.environ.get("RTXOPT_K8V4_VECTOR_V", "0") == "1"
PAR_MERGE = os.environ.get("RTXOPT_K8V4_PAR_MERGE", "0") == "1"
WIDE_VERIFY = os.environ.get("RTXOPT_K8V4_WIDE_VERIFY", "0") == "1"
_wide_verify_logged = False
# FASTDEQ_ALL extends the native sm86 split from B8 to every uniform q4 batch 1..8 and implies FASTDEQ.
# FASTDEQ_MINCHUNK (default: MINCHUNK) is the split floor for native calls with nd < 8 only; the merge uses the
# same value, so the active-split count stays consistent. B8 keeps the shipped geometry.
FASTDEQ_ALL = os.environ.get("RTXOPT_K8V4_FASTDEQ_ALL", "0") == "1"
FASTDEQ_F16 = os.environ.get("RTXOPT_K8V4_FASTDEQ_F16", "0") == "1"
FASTDEQ = FASTDEQ_ALL or FASTDEQ_F16 or os.environ.get("RTXOPT_K8V4_FASTDEQ", "0") == "1"
FASTDEQ_MINCHUNK = int(os.environ.get("RTXOPT_K8V4_FASTDEQ_MINCHUNK", "0")) or None
_fastdeq_logged = set()


def adaptive_nsplit(nd, hkv, q_len, group_size, sms=68):
    """Static capture budget; actual active splits depend on device context length.

    Verify rows reuse one 32-row Q tile (4*6=24 rows). Draft/short verify
    uses 16 rows and budgets three waves instead of two. No CUDA query here.
    """
    if min(nd, hkv, q_len, group_size, sms) < 1 or q_len * group_size > 32:
        raise ValueError("unsupported K8V4 split geometry")
    waves = 3 if q_len * group_size <= 16 else 2
    return max(1, (waves * sms + nd * hkv - 1) // (nd * hkv))


def adaptive_range(length, split, nsplit, block_n=32):
    """CPU mirror of the tile-balanced partition, including empty padding."""
    tiles = (length + block_n - 1) // block_n
    ns = min(max(tiles, 1), nsplit)
    if split >= ns:
        return 0, 0
    return split * tiles // ns * block_n, min(length, (split + 1) * tiles // ns * block_n)


def splitkv_k8b4(q, key_cache, block_table, seq_lens, out, *, nd, q_len, sm_scale, ctas=None, min_chunk=None,
                 cfg=None, adaptive=None, vector_v=None, par_merge=None, wide_verify=None):
    """Uniform decode/verify batch (nd requests x q_len tokens) on the K8/V4-bfp4 cache; key_cache = the (B, N, H, D)
    view from cache_views (its strides address the whole content). No host sync; static grid per (nd, q_len)."""
    hkv = key_cache.shape[2]
    G = q.shape[1] // hkv
    D = q.shape[2]
    rows = 16 if q_len * G <= 16 else 32
    ctas = CTAS if ctas is None else ctas
    min_chunk = MINCHUNK if min_chunk is None else min_chunk
    adaptive = ADAPTIVE if adaptive is None else adaptive
    vector_v = VECTOR_V if vector_v is None else vector_v
    par_merge = PAR_MERGE if par_merge is None else par_merge
    if D != 256 or not 1 <= q_len <= 4 or G * q_len > 32 or nd < 1:
        raise ValueError("K8V4 fast path requires D=256, 1..4 query tokens, <=32 rows and nd>0")
    nsplit = adaptive_nsplit(nd, hkv, q_len, G) if adaptive else max(1, -(-ctas // nd))
    # Explicit unpack holds more live registers under software pipelining.
    # sm_86 AOT: (32,4,1) has no spills; (32,4,3) spills at 24 Q rows.
    wide_verify = WIDE_VERIFY if wide_verify is None else wide_verify
    wide_verify = wide_verify and cfg is None and (nd, q_len, G, hkv, D) == (8, 4, 6, 1, 256)
    if wide_verify:
        block_n, warps, stages = (64, 8, 1)
        global _wide_verify_logged
        if not _wide_verify_logged:
            print(f"RTXOPT_K8V4_WIDE_VERIFY engaged (pid {os.getpid()}) B8 q4 tile=64 warps=8 stages=1",
                  flush=True)
            _wide_verify_logged = True
    else:
        block_n, warps, stages = cfg or ((32, 4, 1) if vector_v else _sk.DEFAULT_CFG)
    n = nd * nsplit * hkv
    ws = _WS.get(q.device)
    if ws is None or ws[0].numel() < n * _sk.WS_ROWS * D:
        ws = _sk.alloc_workspace(max(n, 512), q.device)
        _WS[q.device] = ws
    ws_o, ws_ml = ws
    native = None
    native_nd = nd == 8 or ((FASTDEQ_ALL or FASTDEQ_F16) and 1 <= nd <= 8)
    native_q = (q_len == 4) or (FASTDEQ_F16 and q_len == 1)
    if FASTDEQ and native_nd and native_q and not (adaptive or vector_v or wide_verify or cfg) and (G, hkv) == (6, 1):
        import fastdeq_native
        if fastdeq_native.supports(q, key_cache, block_table, seq_lens, q_len=q_len) and torch.cuda.get_device_capability(q.device) == (8, 6):
            native = fastdeq_native
    if native is not None:
        if nd < 8 and FASTDEQ_MINCHUNK:
            min_chunk = FASTDEQ_MINCHUNK
        native.launch(q, key_cache, block_table, seq_lens, ws_o, ws_ml,
                      sm_scale * 1.4426950408889634, nsplit, min_chunk, q_len=q_len, f16=FASTDEQ_F16)
        log_key = (nd, q_len)
        if log_key not in _fastdeq_logged:
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else q.device.index
            flag = "RTXOPT_K8V4_FASTDEQ_F16" if FASTDEQ_F16 else ("RTXOPT_K8V4_FASTDEQ_ALL" if nd < 8 else "RTXOPT_K8V4_FASTDEQ")
            mode = "fp16-acc" if FASTDEQ_F16 else "fp32-acc"
            print(f"{flag} engaged rank={rank} pid={os.getpid()} B{nd} q{q_len} sm86 {mode} native split "
                  f"nsplit={nsplit} minchunk={min_chunk}", flush=True)
            _fastdeq_logged.add(log_key)
    else:
        _attn_split_k8b4[(nd, nsplit, hkv)](
            q, key_cache, block_table, seq_lens, ws_o, ws_ml, q.stride(0), q.stride(1), key_cache.stride(0),
            key_cache.stride(2), key_cache.stride(1), block_table.stride(0), sm_scale * 1.4426950408889634, nsplit,
            min_chunk, QLEN=q_len, G=G, ROWS=rows, D=D, PAGE=key_cache.shape[1], BLOCK_N=block_n, WS_R=_sk.WS_ROWS,
            ADAPTIVE=adaptive, VECTOR_V=vector_v, WIDE_VERIFY=wide_verify, num_warps=warps, num_stages=stages)
    if par_merge:
        _merge_k8b4_parallel[(nd, q_len * G * (D // 32), hkv)](
            out, ws_o, ws_ml, seq_lens, out.stride(0), out.stride(1), nsplit, min_chunk,
            QLEN=q_len, G=G, D=D, WS_R=_sk.WS_ROWS, NS=triton.next_power_of_2(nsplit), BD=32,
            BLOCK_N=block_n, ADAPTIVE=adaptive, num_warps=4)
    else:
        # The legacy merge needs the identical active-split count. In the
        # adaptive partition it is ceil(L / BLOCK_N), capped by nsplit.
        _sk._attn_merge[(nd, q_len * G, hkv)](
            out, ws_o, ws_ml, seq_lens, out.stride(0), out.stride(1), 1.0, nsplit,
            block_n if adaptive else min_chunk,
            QLEN=q_len, G=G, D=D, WS_R=_sk.WS_ROWS, SB=16, num_warps=2)
    return out


class _KernelShim:
    """Stands in for int4_per_token_head._attn_packed: same launch syntax, adds V_FMT."""

    def __init__(self, vfmt):
        self.v = VFMTS[vfmt]

    def __getitem__(self, grid):
        def launch(**kw):
            return _attn_k8v4[grid](**kw, V_FMT=self.v)
        return launch


# ------------------------------------------------------------------------------------------------------------------
# Cache views, write and read entry points
# ------------------------------------------------------------------------------------------------------------------

def cache_views(kv_cache, D, vfmt):
    """kv_cache: logical (num_blocks, nkv, block_size, content) uint8 (any physical strides) ->
    key (B, N, H, D), value (B, N, H, D/2) uint8 views, vmeta fp32 view (B, N, H) at the meta offset."""
    nb, nkv, bs, content = kv_cache.shape
    assert content == content_bytes(D, vfmt), (content, D, vfmt)
    raw = kv_cache.view(torch.uint8).transpose(1, 2)            # (B, N, H, C)
    key = raw[..., :D]
    val = raw[..., D:D + D // 2]
    st = kv_cache.stride()
    for s in (st[0], st[1], st[2]):
        assert s % 4 == 0, st
    base = torch.tensor([], dtype=torch.float32, device=kv_cache.device).set_(kv_cache.untyped_storage())
    off = kv_cache.storage_offset() + D + D // 2
    assert off % 4 == 0
    meta = torch.as_strided(base, size=(nb, bs, nkv), stride=(st[0] // 4, st[2] // 4, st[1] // 4),
                            storage_offset=off // 4)
    return key, val, meta


def write(key, value, key_cache, value_cache, slot_mapping, vfmt):
    """key/value [N, H, D]; key_cache = cache_views()[0] (B, N, H, D) - its strides address the whole content."""
    N, H, D = key.shape
    rows = quant_rows(key, value, vfmt)
    C = rows.shape[-1]
    _scatter_rows[(N, H)](rows, slot_mapping, key_cache, key_cache.stride(0), key_cache.stride(1),
                          key_cache.stride(2), H, BLOCK_SIZE=key_cache.shape[1], C=C,
                          CP=triton.next_power_of_2(C))


def output_fixup(out, vfmt):
    if vfmt == "int4":
        D = out.shape[-1]
        out.copy_((rht(out.float(), inverse=True) / D).to(out.dtype))


# ------------------------------------------------------------------------------------------------------------------
# vLLM patch
# ------------------------------------------------------------------------------------------------------------------

def patch_triton_attn(mod=None):
    """sitecustomize hook on vllm.v1.attention.backends.triton_attn."""
    import sys
    return patch(log=lambda m: print(f"{m} (pid {os.getpid()})", file=sys.stderr, flush=True))


def patch(log=print):
    vfmt = vfmt_from_env()
    if vfmt is None:
        return False
    import vllm.v1.attention.backends.triton_attn as ta
    import vllm.v1.attention.ops.int4_per_token_head as i4
    from vllm.v1.kv_cache_interface import KVQuantMode  # noqa: F401  (import check)

    B = ta.TritonAttentionBackend
    orig_spec = B.customize_spec.__func__

    @classmethod
    def customize_spec(cls, spec):
        out = orig_spec(cls, spec)
        if spec.state_content_bytes is None and spec.kv_quant_mode.name == "INT4_PER_TOKEN_HEAD":
            from dataclasses import replace
            out = replace(spec, state_content_bytes=content_bytes(spec.head_size, vfmt))
        return out

    B.customize_spec = customize_spec

    Impl = ta.TritonAttentionImpl
    orig_pth = Impl._pth_key_value_caches

    def _pth_key_value_caches(self, kv_cache):
        if self._kv_quant_mode.name != "INT4_PER_TOKEN_HEAD":
            return orig_pth(self, kv_cache)
        if getattr(self, "_k8v4_views", None) is None or self._k8v4_views[0] is not kv_cache:
            k, v, m = cache_views(kv_cache, self.head_size, vfmt)
            if fast and kv_cache.device not in _WS:                 # eager, before any graph capture
                _WS[kv_cache.device] = _sk.alloc_workspace(512, kv_cache.device)
            self._k8v4_views = (kv_cache, k, v, m)
            self._k_scale_cache = m
            self._v_scale_cache = m
        return self._k8v4_views[1], self._k8v4_views[2]

    Impl._pth_key_value_caches = _pth_key_value_caches

    fast = vfmt == "bfp4" and os.environ.get("RTXOPT_K8V4_FAST", "1") == "1"
    prefill_fa2 = fast and os.environ.get("RTXOPT_K8V4_PREFILL", "fa2") == "fa2"
    mixsplit = prefill_fa2 and os.environ.get("RTXOPT_K8V4_MIXSPLIT", "0") == "1"

    trace = _K8V4Trace.from_env()

    def reshape_and_cache_int4(key, value, key_cache, value_cache, slot_mapping, *, k_scale_cache, v_scale_cache):
        if fast:
            write_fused(key, value, key_cache, slot_mapping)
        else:
            write(key, value, key_cache, value_cache, slot_mapping, vfmt)

    i4.reshape_and_cache_int4 = reshape_and_cache_int4

    def unified_attention_int4(q, k_cache, v_cache, out, **kw):
        max_k = kw.pop("max_seqlen_k", None)
        mq = kw["max_seqlen_q"]
        nd = kw["seqused_k"].shape[0]
        if (fast and 1 <= mq <= 4 and q.shape[0] == nd * mq and kw.get("sinks") is None
                and kw.get("alibi_slopes") is None and not kw.get("softcap") and kw["window_size"][0] < 0
                and kw.get("mm_prefix_range") is None and kw.get("output_scale") is None):
            if trace is not None:
                trace.record("fast")
            splitkv_k8b4(q, k_cache, kw["block_table"], kw["seqused_k"], out, nd=nd, q_len=mq,
                         sm_scale=kw["softmax_scale"])
            return
        if (prefill_fa2 and kw.get("sinks") is None and kw.get("alibi_slopes") is None and not kw.get("softcap")
                and kw["window_size"][0] < 0 and kw.get("mm_prefix_range") is None
                and kw.get("output_scale") is None):
            prefill_k8b4(q, k_cache, out, max_seqlen_k=max_k, split_decode=mixsplit, trace=trace, **kw)
            return
        if trace is not None:
            trace.record("packed")
        i4._launch_packed_attn(q=q, k_cache=k_cache, v_cache=v_cache, out=out, packing_factor=2, **kw)
        output_fixup(out, vfmt)

    i4.unified_attention_int4 = unified_attention_int4
    i4._attn_packed = _KernelShim(vfmt)
    for flag, enabled in (("RTXOPT_K8V4_ADAPTIVE", ADAPTIVE), ("RTXOPT_K8V4_VECTOR_V", VECTOR_V),
                          ("RTXOPT_K8V4_PAR_MERGE", PAR_MERGE)):
        if fast and enabled:
            log(f"{flag} engaged: K8/bfp4 decode/verify only, cache and writer unchanged")
    log(f"RTXOPT_K8V4 engaged: V={vfmt} fast={int(fast)} prefill={'fa2' if prefill_fa2 else 'triton'} cap={PREFILL_CAP} mixsplit={int(mixsplit)} trace={int(trace is not None)} minchunk={MINCHUNK} ctas={CTAS}, content {content_bytes(256, vfmt)} B/slot/head at D=256 (fp8 512)")
    return True
