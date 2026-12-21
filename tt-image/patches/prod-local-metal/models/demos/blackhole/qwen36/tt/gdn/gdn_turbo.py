# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""QWEN36_GDN_TURBO=1: Phase-4 Blackhole-native GDN prefill pipeline (firt2_v4 + ab_bg_f32 +
96-core GdnTurboFused hierarchical Schur WY inverse + gatek_norm2) for Qwen3.8-27B TP=2.

Replaces the stock multi-op GDN prefill chain (gdn_qrm + kda conv + l2_norm q/k + ab slices +
sigmoid/softplus + chunk_gated_delta_rule + gdn_tail + silu_mul) with 4 fused JIT generic_ops:
  1. firt2_v4 (110-core LoFi): zero-untilize FPU Toeplitz-shift 4-tap causal conv1d + SiLU +
     balanced 8-head Q/K L2-norm with folded 1/sqrt(128) scale + direct TILE conv_new_state.
  2. ab_bg_f32 (110-core HiFi4/fp32): reads a, b tiles in-place from qkvzab -> fp32 [1, T, 32]
     beta & g.
  3. GdnTurboFused (96-core 1-program, 24 compact 2x2 clusters for HV=24, HK=8, NP=2, NS=2):
     2->4->8->16->32 hierarchical block Schur WY inverse (7 DST passes, TF32-safe), VectorMode::C
     col-0 exp_tile, NS=2 V-column split scan, in-kernel zero-state fast path.
  4. gatek_norm2 (110-core): RMSNorm(o) * w * SiLU(z) reading z directly from qkvzab -> flat
     [1, 1, T, Nv*Dv] (bf16 or bf8_b).

All kernels are JIT-compiled via ttnn.generic_op (SourceType.SOURCE_CODE, no image rebuild).
Gated on QWEN36_GDN_TURBO=1 (default OFF) with fail-closed warmup self-test + wrong-input rung.

Issue #71 on this path:
  QWEN36_GDN_G_FP32=1 is honoured: prepare_layer_consts builds dtb_tile / aneg_tile FLOAT32 from the loader's fp32
  copies (dt_bias_f32, neg_exp_A_f32 = -exp(A_log) on the host in fp32) and ab_bg_f32 compiles with GDN_G_FP32: the
  constants unpack straight to the fp32 DEST and add / softplus / mul run as SFPU fp32 (no TF32 srcA/srcB operand).
  Flag off, every descriptor and the preprocessed kernel sources are what they were. Banner "QWEN36_GDN_TURBO g_fp32
  engaged: dtb/aneg FLOAT32, ..." from the served call; self-test _selftest_gate_fp32 (bar G32_BAR) with a bf16-const
  wrong-input branch at every boot.

  QWEN36_GDN_AB_BF8 and Turbo -- REFUSED at load (tp.py), not implemented. Design note:
  Turbo reads a/b in place from the fused bf4 qkvzab AGMM output (ab_bg_f32_reader: tiles a_col//32, b_col//32), so a
  bf8 a/b needs a second source tensor. On the served path x is K-sharded (the fused AGMM skipped the norm's gather),
  so tp._project_ab8's way -- clone + all_gather x to full width, then ab8_col -- adds per GDN layer and chunk one
  all-gather of [T, 2560] bf16 (5.2 MB/chip at T=2048, the same bytes a prefill reduce-scatter moves) and one
  [T, 5120] x [5120, 48] bf8 matmul with only 2 output tile columns. ESTIMATE, not measured: ~0.15-0.25 ms per layer
  (the gather ~0.1-0.13 ms by analogy with the profiled RS, 16.09 ms/chunk over 128 RS; the thin matmul ~0.05 ms),
  so ~7-12 ms per 2048-token chunk over 48 GDN layers, ~1-2% of a ~650 ms chunk. A cheaper design avoids the gather:
  a row-sharded [2560, 2*64] bf8 weight laid out [a|0x8|b|0x8] per chip (both chips' columns), a partial matmul on
  the K-shard and an all-reduce of [T, 128] fp32 (~1 MB), then ab_bg_f32 reads a/b from that tile-aligned buffer with
  NQ=4, a_col=0, b_col=32 (ESTIMATE ~0.05-0.08 ms/layer, ~3-4 ms/chunk). Not built because LEDGER
  R-2026-09-25-gdn-gate-fp32 measured that a/b bf8 ALONE does not move the per-layer error (L6 18.70% vs 19.13%):
  G_FP32 is the dominant term, and AB_BF8 only adds once the gate is fp32 (the 2.4-3.5% rows were both together).
  Build it only if the G_FP32 quality gate (KL vs the FP8 teacher) leaves a gap that a/b explain.

NO ttsim number is a performance number.
"""

import math
import os
import struct
from pathlib import Path

import torch
import ttnn
from loguru import logger

ENV = "QWEN36_GDN_TURBO"
MUSTFAIL_ENV = ENV + "_MUSTFAIL"
O_FP32_ENV = ENV + "_O_FP32"
OUT_BF8_ENV = ENV + "_OUT_BF8"

_MODE = os.environ.get(ENV, "0")
if _MODE not in ("0", "1"):
    raise RuntimeError(f"{ENV} must be 0 or 1; got {_MODE!r}")
_MF = os.environ.get(MUSTFAIL_ENV, "0")
if _MF not in ("0", "1"):
    raise RuntimeError(f"{MUSTFAIL_ENV} must be 0 or 1; got {_MF!r}")
if _MF == "1" and _MODE != "1":
    raise RuntimeError(f"{MUSTFAIL_ENV}=1 needs {ENV}=1")

TILE = 32
_KDIR = Path(__file__).resolve().parent / "kernels" / "gdn_turbo"
_SRC = {}
_RCFG = ttnn.ReaderConfigDescriptor()
_WCFG = ttnn.WriterConfigDescriptor()

_SHIFT_CACHE = {}
_CONST_CACHE = {}
_PLAN_CACHE = {}
_tested = {}
_logged = set()


def enabled():
    return _MODE == "1"


def mustfail():
    return _MF == "1"


def o_fp32():
    return os.environ.get(O_FP32_ENV, "0") == "1"


def out_bf8():
    return os.environ.get(OUT_BF8_ENV, "0") == "1"


def qkv_bf8():
    return os.environ.get("QWEN36_GDN_TURBO_QKV_BF8", "0") == "1"


def prep_fidelity():
    v = os.environ.get("QWEN36_GDN_TURBO_PREP_FID", "hifi4").strip().lower()
    if v == "hifi2":
        return ttnn.MathFidelity.HiFi2
    if v == "hifi3":
        return ttnn.MathFidelity.HiFi3
    if v == "hifi4":
        return ttnn.MathFidelity.HiFi4
    raise ValueError(f"QWEN36_GDN_TURBO_PREP_FID={v!r}: expected hifi2|hifi3|hifi4")


def _src(name):
    if name not in _SRC:
        _SRC[name] = (_KDIR / name).read_text()
    return _SRC[name]


def _f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _acc_ct(*ts):
    return [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]


def _kern(name, crs, ct, rt, cfg, common_rt=None, defines=None):
    kw = dict(
        kernel_source=_src(name),
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=crs,
        compile_time_args=ct,
        runtime_args=rt,
        config=cfg,
    )
    if common_rt is not None:
        kw["common_runtime_args"] = common_rt
    if defines:
        kw["defines"] = list(defines)
    return ttnn.KernelDescriptor(**kw)


def _shift_tiles(mesh):
    key = id(mesh)
    if key not in _SHIFT_CACHE:
        mats = [torch.eye(32, dtype=torch.bfloat16)]
        for k in (1, 2, 3):
            S = torch.zeros(32, 32, dtype=torch.bfloat16)
            for i in range(k, 32):
                S[i, i - k] = 1.0
            mats.append(S)
        for k in (1, 2, 3):
            P = torch.zeros(32, 32, dtype=torch.bfloat16)
            for i in range(k):
                P[i, 32 - k + i] = 1.0
            mats.append(P)
        C_save = torch.zeros(32, 32, dtype=torch.bfloat16)
        for i in range(3):
            C_save[i, 29 + i] = 1.0
        mats.append(C_save)
        C_init = torch.zeros(32, 32, dtype=torch.bfloat16)
        for i in range(3):
            C_init[29 + i, i] = 1.0
        mats.append(C_init)
        mats.append(torch.ones(32, 32, dtype=torch.bfloat16))
        cat = torch.cat(mats, dim=1).reshape(1, 1, 32, 10 * 32).contiguous()
        _SHIFT_CACHE[key] = ttnn.from_torch(
            cat,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    return _SHIFT_CACHE[key]


def _turbo_consts(mesh, hv=24):
    key = (id(mesh), hv)
    if key not in _CONST_CACHE:
        eye = torch.eye(32, dtype=torch.float32)
        tril = torch.tril(torch.ones(32, 32, dtype=torch.float32))
        ones = torch.ones(32, 32, dtype=torch.float32)
        ii = torch.arange(32).unsqueeze(1)
        jj = torch.arange(32).unsqueeze(0)
        blk = lambda sz: ((ii // sz) == (jj // sz)).float()  # noqa: E731
        m2 = blk(2)
        m4 = blk(4) - m2
        m8 = blk(8) - blk(4)
        m16 = blk(16) - blk(8)
        m32 = 1.0 - blk(16)
        im1 = eye - 1.0
        const9 = torch.cat([eye, tril, ones, m2, m4, im1, m8, m16, m32], dim=1).reshape(1, 1, 32, 9 * 32).contiguous()
        ehs = []
        for h in range(hv):
            e = torch.zeros(32, 32, dtype=torch.float32)
            e[h, 0] = 1.0
            ehs.append(e)
        col_sel = torch.cat(ehs, dim=1).reshape(1, 1, 32, hv * 32).contiguous()
        rep = ttnn.ReplicateTensorToMesh(mesh)
        _dram = ttnn.DRAM_MEMORY_CONFIG
        c9 = ttnn.from_torch(const9, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram)
        eh = ttnn.from_torch(col_sel, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram)
        _CONST_CACHE[key] = (c9, eh)
    return _CONST_CACHE[key]


def g_fp32_consts(layer_consts):
    """True when the layer's gate constants are FLOAT32 (QWEN36_GDN_G_FP32=1, issue #71): ab_bg_f32 then runs the
    whole gate as fp32 SFPU math. Read off the tiles themselves, so the kernel cannot disagree with what was built."""
    return layer_consts["dtb_tile"].dtype == ttnn.float32


def prepare_layer_consts(mesh, conv_taps, dt_bias, neg_exp_A, norm_w, D, Nv, Dv, dt_bias_f32=None, neg_exp_A_f32=None):
    """Build per-layer tile-replicated constants once (eager, before trace capture).

    dt_bias_f32 / neg_exp_A_f32 (QWEN36_GDN_G_FP32=1, issue #71): the loader's separate fp32 copies (A_log/dt_bias
    kept fp32, -exp(A_log) on the host in fp32). When both are given, dtb_tile / aneg_tile are built FLOAT32 from
    them and ab_bg_f32 switches to its fp32-exact gate. When neither is given the tiles are bf16 exactly as before."""
    if (dt_bias_f32 is None) != (neg_exp_A_f32 is None):
        raise RuntimeError("QWEN36_GDN_TURBO g_fp32: dt_bias_f32 and neg_exp_A_f32 must be given together")
    g32 = dt_bias_f32 is not None
    nd = mesh.get_num_devices()
    _dram = ttnn.DRAM_MEMORY_CONFIG

    # 1. taps_tile: per-device [1, 1, 4*32, D] bf16 TILE
    per_dev_taps = []
    for d in range(nd):
        rows = []
        for t in conv_taps:
            w = ttnn.to_torch(ttnn.get_device_tensors(t)[d]).reshape(-1)[:D].to(torch.bfloat16)
            rows.append(w.reshape(1, D).expand(32, D))
        per_dev_taps.append(torch.cat(rows, dim=0).reshape(1, 1, 4 * 32, D))
    taps_tile = ttnn.from_torch(
        torch.cat(per_dev_taps, dim=0).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        memory_config=_dram,
    )

    # 2. dtb_tile & aneg_tile: per-device [1, 1, 32, 32] TILE (padded to 32 cols); bf16, or FLOAT32 under g_fp32
    def _rowrep32(tensor, tdt=torch.bfloat16, ddt=ttnn.bfloat16):
        shards = []
        for d in range(nd):
            v = ttnn.to_torch(ttnn.get_device_tensors(tensor)[d]).reshape(-1)[:Nv].to(tdt)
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

    if g32:
        if dt_bias_f32.dtype != ttnn.float32 or neg_exp_A_f32.dtype != ttnn.float32:
            raise RuntimeError(
                f"QWEN36_GDN_TURBO g_fp32: the fp32 gate copies are {dt_bias_f32.dtype}/{neg_exp_A_f32.dtype}, "
                "not FLOAT32; building fp32 tiles from them would serve bf16 values as fp32 (inert flag)"
            )
        dtb_tile = _rowrep32(dt_bias_f32, torch.float32, ttnn.float32)
        aneg_tile = _rowrep32(neg_exp_A_f32, torch.float32, ttnn.float32)
    else:
        dtb_tile = _rowrep32(dt_bias)
        aneg_tile = _rowrep32(neg_exp_A)

    # 3. w_norm32: [1, 1, 32, Dv] bf16 TILE (replicated across devices)
    nw = ttnn.to_torch(ttnn.get_device_tensors(norm_w)[0]).reshape(-1)[:Dv].to(torch.bfloat16)
    w_norm32 = ttnn.from_torch(
        nw.reshape(1, 1, 1, Dv).expand(1, 1, 32, Dv).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        memory_config=_dram,
    )
    return dict(taps_tile=taps_tile, dtb_tile=dtb_tile, aneg_tile=aneg_tile, w_norm32=w_norm32)


def firt2_call(dev, taps_tile, qkvzab, conv_state, T, D, qk_dim, norm_qk=True, write_st=True, eps=1e-6):
    """Zero-untilize FPU Toeplitz 4-tap conv1d + SiLU + balanced Q/K L2-norm + TILE new_conv."""
    W = 4
    NT, KT, NK, NR, NG = D // 32, qk_dim // 32, qk_dim // 128, T // 32, D // 128
    NQ = -(-int(qkvzab.shape[-1]) // 32)
    shift = _shift_tiles(dev)
    has_prev = conv_state is not None
    cs_in = conv_state if has_prev else shift
    _dram = ttnn.DRAM_MEMORY_CONFIG

    qkv_dt = ttnn.bfloat8_b if qkv_bf8() else ttnn.bfloat16
    tbo = 1088 if qkv_dt == ttnn.bfloat8_b else 2048
    q = ttnn.allocate_tensor_on_device(ttnn.Shape([1, T, qk_dim]), qkv_dt, ttnn.TILE_LAYOUT, dev, _dram)
    k = ttnn.allocate_tensor_on_device(ttnn.Shape([1, T, qk_dim]), qkv_dt, ttnn.TILE_LAYOUT, dev, _dram)
    v = ttnn.allocate_tensor_on_device(ttnn.Shape([1, T, D - 2 * qk_dim]), qkv_dt, ttnn.TILE_LAYOUT, dev, _dram)
    st = (
        ttnn.allocate_tensor_on_device(ttnn.Shape([1, 3, D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, _dram)
        if write_st
        else shift
    )

    tb = 2048
    tbx = 1088 if qkvzab.dtype == ttnn.bfloat8_b else 2048
    pk = ("firt2", id(dev), NR, NG, NK, qkvzab.dtype, qkv_dt)
    plan = _PLAN_CACHE.get(pk)
    if plan is None:
        g = dev.compute_with_storage_grid_size()
        U_qk = (2 * NK) * NR
        U_v = (NG - 2 * NK) * NR
        nc = min(g.x * g.y, max(U_qk, U_v))
        coords = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc)]
        cset = (
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
            if nc == g.x * g.y
            else ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        )
        rta = ttnn.RuntimeArgs()
        for i, c in enumerate(coords):
            q0 = i * U_qk // nc
            q1 = (i + 1) * U_qk // nc
            v0 = U_qk + i * U_v // nc
            v1 = U_qk + (i + 1) * U_v // nc
            rta[c.x][c.y] = [q0, q1, v0, v1, NR]
        cbs = [
            ttnn.CBDescriptor(total_size=2 * W * tbx, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(0, qkvzab.dtype, tbx)]),
            ttnn.CBDescriptor(total_size=4 * W * tb, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.bfloat16, tb)]),
            ttnn.CBDescriptor(total_size=10 * tb, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(2, ttnn.bfloat16, tb)]),
            ttnn.CBDescriptor(total_size=4 * W * tb, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(3, ttnn.bfloat16, tb)]),
            ttnn.CBDescriptor(total_size=4 * W * tb, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(4, ttnn.bfloat16, tb)]),
            ttnn.CBDescriptor(total_size=W * tb, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(5, ttnn.bfloat16, tb)]),
            ttnn.CBDescriptor(total_size=W * tb, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(6, ttnn.bfloat16, tb)]),
            ttnn.CBDescriptor(total_size=1 * tb, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(7, ttnn.bfloat16, tb)]),
            ttnn.CBDescriptor(total_size=W * tb, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(9, ttnn.bfloat16, tb)]),
            ttnn.CBDescriptor(total_size=2 * W * tbo, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(16, qkv_dt, tbo)]),
            ttnn.CBDescriptor(total_size=W * tb, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(17, ttnn.bfloat16, tb)]),
        ]
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.LoFi,
            fp32_dest_acc_en=False,
            math_approx_mode=True,
        )
        plan = (cset, rta, cbs, cc)
        _PLAN_CACHE[pk] = plan
    cset, rta, cbs, cc = plan

    scale_bits = _f32_bits(1.0 / math.sqrt(128.0))
    eps_bits = _f32_bits(eps)
    kernels = [
        _kern(
            "firt2_v4_reader.cpp",
            cset,
            [W, NT, NQ, tbx, int(has_prev)] + _acc_ct(qkvzab, cs_in, taps_tile, shift),
            rta,
            _RCFG,
            common_rt=[qkvzab.buffer_address(), cs_in.buffer_address(), taps_tile.buffer_address(), shift.buffer_address()],
        ),
        _kern(
            "firt2_v4_compute.cpp",
            cset,
            [W, int(has_prev), int(write_st), int(norm_qk), NK, scale_bits, eps_bits],
            rta,
            cc,
        ),
        _kern(
            "firt2_writer.cpp",
            cset,
            [W, NT, KT, int(write_st), tbo] + _acc_ct(q, k, v, st),
            rta,
            _WCFG,
            common_rt=[q.buffer_address(), k.buffer_address(), v.buffer_address(), st.buffer_address()],
        ),
    ]
    ttnn.generic_op([qkvzab, cs_in, taps_tile, shift, q, k, v, st], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return (q, k, v), (st if write_st else None)


def ab_bg_f32_call(dev, qkvzab, dtb_tile, aneg_tile, T, a_col, b_col, valid_mask=None):
    """In-place a, b -> fp32 [1, T, 32] beta & g (with optional valid_mask)."""
    NR = T // 32
    NQ = -(-int(qkvzab.shape[-1]) // 32)
    TBQ = 1088 if qkvzab.dtype == ttnn.bfloat8_b else 2048
    has_mask = valid_mask is not None
    m_in = valid_mask if has_mask else dtb_tile
    _dram = ttnn.DRAM_MEMORY_CONFIG
    beta = ttnn.allocate_tensor_on_device(ttnn.Shape([1, T, 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, _dram)
    gdec = ttnn.allocate_tensor_on_device(ttnn.Shape([1, T, 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, _dram)
    # QWEN36_GDN_G_FP32 (issue #71): FLOAT32 dt_bias / A_neg tiles. The FPU add_tiles / mul_tiles path would round
    # them (and the softplus result) to TF32 in srcA/srcB, so the g32 variant unpacks a, dt_bias, A_neg straight to
    # the fp32 DEST and runs add / softplus / mul as SFPU fp32 math (no pack/unpack round trip of softplus).
    g32 = dtb_tile.dtype == ttnn.float32
    if g32 != (aneg_tile.dtype == ttnn.float32):
        raise RuntimeError(f"ab_bg_f32: dt_bias tile {dtb_tile.dtype} and A_neg tile {aneg_tile.dtype} must match")
    if not g32 and dtb_tile.dtype != ttnn.bfloat16:
        raise RuntimeError(f"ab_bg_f32: gate constant tiles must be bfloat16 or float32; got {dtb_tile.dtype}")
    TBC = 4096 if g32 else 2048
    cdt = ttnn.float32 if g32 else ttnn.bfloat16

    pk = ("ab_bg_f32", id(dev), NR, qkvzab.dtype) + (("g32",) if g32 else ())
    plan = _PLAN_CACHE.get(pk)
    if plan is None:
        g = dev.compute_with_storage_grid_size()
        nc = min(g.x * g.y, NR)
        coords = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc)]
        cset = (
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
            if nc == g.x * g.y
            else ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        )
        rrw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(coords):
            r0 = i * NR // nc
            r1 = (i + 1) * NR // nc
            rrw[c.x][c.y] = [r0, r1]
            rc[c.x][c.y] = [r1 - r0]
        tb_bf, tb_f32 = 2048, 4096
        cbs = [
            ttnn.CBDescriptor(total_size=2 * TBQ, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(0, qkvzab.dtype, TBQ)]),
            ttnn.CBDescriptor(total_size=2 * TBQ, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(1, qkvzab.dtype, TBQ)]),
            ttnn.CBDescriptor(total_size=1 * TBC, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(2, cdt, TBC)]),
            ttnn.CBDescriptor(total_size=1 * TBC, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(3, cdt, TBC)]),
            ttnn.CBDescriptor(total_size=2 * tb_f32, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(4, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=2 * tb_f32, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(5, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=2 * tb_f32, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(16, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=2 * tb_f32, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(17, ttnn.float32, tb_f32)]),
        ]
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        if g32:
            # dt_bias (2), A_neg (3) and the fp32 valid_mask (5) unpack straight to the fp32 DEST (gdn_tail._cfg_gate
            # pattern); a (0) and b (1) stay on the srcA path (bf16 / bf8_b are exact in TF32).
            modes = [ttnn.UnpackToDestMode.Default] * 64  # NUM_CIRCULAR_BUFFERS (the JIT build checks the length)
            for i in (2, 3, 5):
                modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cc.unpack_to_dest_mode = modes
        plan = (cset, rrw, rc, cbs, cc)
        _PLAN_CACHE[pk] = plan
    cset, rrw, rc, cbs, cc = plan
    gdefs = [("GDN_G_FP32", "1")] if g32 else None

    kernels = [
        _kern(
            "ab_bg_f32_reader.cpp",
            cset,
            [NQ, a_col // 32, b_col // 32, TBQ, int(has_mask)] + _acc_ct(qkvzab, dtb_tile, aneg_tile, m_in),
            rrw,
            _RCFG,
            common_rt=[qkvzab.buffer_address(), dtb_tile.buffer_address(), aneg_tile.buffer_address(), m_in.buffer_address()],
            defines=gdefs,
        ),
        _kern("ab_bg_f32_compute.cpp", cset, [int(has_mask)], rc, cc, defines=gdefs),
        _kern(
            "ab_bg_f32_writer.cpp",
            cset,
            _acc_ct(beta, gdec),
            rrw,
            _WCFG,
            common_rt=[beta.buffer_address(), gdec.buffer_address()],
        ),
    ]
    ttnn.generic_op([qkvzab, dtb_tile, aneg_tile, m_in, beta, gdec], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return beta, gdec


def gdn_turbo_fused_call(dev, q, k, v, g_dec, beta, init_state=None, o_dtype=ttnn.bfloat16, hk=8, hv=24, inplace_state=False):
    """Fused 96-core 1-program GDN prep -> scan for Qwen3.8-27B TP=2 (hk=8, hv=24, NP=2, NS=2).

    24 compact 2x2 clusters on the 11x10 Blackhole grid:
      heads  0..19: (x0, y0) = ((h % 5) * 2, (h // 5) * 2)  in x=0..9, y=0..7
      heads 20..23: (x0, y0) = ((h - 20) * 2, 8)            in x=0..7, y=8..9
    Each 2x2 cluster holds 2 V-split scan receivers (x0, y0..y0+1) and 2 prep producers (x0+1, y0..y0+1).
    """
    HK, HV, KT, VT_FULL = hk, hv, 4, 4
    NP, NS = 2, 2
    assert HV == 24 and HK == 8, f"gdn_turbo_fused_call expects HV=24, HK=8; got HV={HV}, HK={HK}"
    VT_S = VT_FULL // NS
    T = int(q.shape[1])
    NC = T // 32
    TBO = 2048 if o_dtype == ttnn.bfloat16 else 4096
    o_bf16 = int(o_dtype == ttnn.bfloat16)
    const9, col_sel = _turbo_consts(dev, hv=HV)
    has_init = init_state is not None
    s0_in = init_state if has_init else const9
    s0_cast = None
    s_bf16 = 0
    if has_init:
        if s0_in.dtype == ttnn.bfloat16:
            s_bf16 = 1
        elif s0_in.dtype != ttnn.float32:
            s0_cast = ttnn.typecast(s0_in, ttnn.float32)
            s0_in = s0_cast

    state_dt = ttnn.bfloat16 if s_bf16 else ttnn.float32
    tbs = 2048 if s_bf16 else 4096
    _dram = ttnn.DRAM_MEMORY_CONFIG
    o_out = ttnn.allocate_tensor_on_device(ttnn.Shape([HV, T, 128]), o_dtype, ttnn.TILE_LAYOUT, dev, _dram)
    if inplace_state and has_init and s0_cast is None and s0_in.dtype in (ttnn.float32, ttnn.bfloat16):
        # Race-free in-place state update: each scan receiver core owns a disjoint (h, v_off) slice,
        # reads s0_in once before the NC-chunk loop (scan_rx), and writes final_s once after (scan_wr).
        # Supports both float32 and production bfloat16 (QWEN35_GDN_STATE_BF16=1) with zero typecasts/copies.
        final_s = s0_in
    else:
        final_s = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HV, 128, 128]), state_dt, ttnn.TILE_LAYOUT, dev, _dram)

    qkv_dt = q.dtype
    tb_qkv = 1088 if qkv_dt == ttnn.bfloat8_b else 2048
    prep_fid = prep_fidelity()
    scan_fid = ttnn.MathFidelity.HiFi2
    pk = ("gdn_turbo_hv24", id(dev), HK, HV, NP, NS, NC, o_dtype, qkv_dt, prep_fid, scan_fid, s_bf16)
    plan = _PLAN_CACHE.get(pk)
    if plan is None:
        rcv_cores, prod_cores = [], []
        for h in range(HV):
            if h < 20:
                x0, y0 = (h % 5) * 2, (h // 5) * 2
            else:
                x0, y0 = (h - 20) * 2, 8
            rcv_cores.append((h, 0, ttnn.CoreCoord(x0, y0)))
            rcv_cores.append((h, 1, ttnn.CoreCoord(x0, y0 + 1)))
            prod_cores.append((h, 0, ttnn.CoreCoord(x0 + 1, y0)))
            prod_cores.append((h, 1, ttnn.CoreCoord(x0 + 1, y0 + 1)))

        rcv_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for _, _, c in rcv_cores])
        prod_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for _, _, c in prod_cores])
        union_set = ttnn.CoreRangeSet(
            [ttnn.CoreRange(c, c) for _, _, c in rcv_cores] + [ttnn.CoreRange(c, c) for _, _, c in prod_cores]
        )

        tb_f32, tb_bf, NBUF = 4096, 2048, NP
        cbs = [
            # Union hand-off CBs (identical base addresses on producer & receiver)
            ttnn.CBDescriptor(total_size=NBUF * VT_S * tb_f32, core_ranges=union_set, format_descriptors=[ttnn.CBFormatDescriptor(14, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=NBUF * KT * tb_f32, core_ranges=union_set, format_descriptors=[ttnn.CBFormatDescriptor(18, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=NBUF * KT * tb_f32, core_ranges=union_set, format_descriptors=[ttnn.CBFormatDescriptor(19, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=NBUF * KT * tb_f32, core_ranges=union_set, format_descriptors=[ttnn.CBFormatDescriptor(24, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=NBUF * 1 * tb_f32, core_ranges=union_set, format_descriptors=[ttnn.CBFormatDescriptor(13, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=NBUF * 1 * tb_f32, core_ranges=union_set, format_descriptors=[ttnn.CBFormatDescriptor(20, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=NBUF * 1 * tb_f32, core_ranges=union_set, format_descriptors=[ttnn.CBFormatDescriptor(22, ttnn.float32, tb_f32)]),
            # Producer-only CBs
            ttnn.CBDescriptor(total_size=2 * KT * tb_qkv, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(0, qkv_dt, tb_qkv)]),
            ttnn.CBDescriptor(total_size=2 * KT * tb_qkv, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(1, qkv_dt, tb_qkv)]),
            ttnn.CBDescriptor(total_size=2 * VT_FULL * tb_qkv, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(2, qkv_dt, tb_qkv)]),
            ttnn.CBDescriptor(total_size=2 * tb_f32, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(3, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=2 * tb_f32, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(4, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=9 * tb_f32, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(5, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=1 * tb_f32, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(6, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=1 * tb_f32, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(7, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=1 * tb_f32, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(8, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=1 * tb_f32, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(9, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=1 * tb_f32, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(10, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=2 * tb_f32, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(11, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=1 * tb_f32, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(12, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=KT * tb_f32, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(15, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=4 * tb_f32, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(16, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=2 * tb_f32, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(17, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=2 * tb_f32, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(21, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=1 * tb_f32, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(23, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=1 * tb_f32, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(26, ttnn.float32, tb_f32)]),
            # Receiver-only CBs
            ttnn.CBDescriptor(total_size=KT * VT_S * tb_f32, core_ranges=rcv_set, format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=KT * VT_S * tb_f32, core_ranges=rcv_set, format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=KT * VT_S * tb_f32, core_ranges=rcv_set, format_descriptors=[ttnn.CBFormatDescriptor(2, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=1 * tb_f32, core_ranges=rcv_set, format_descriptors=[ttnn.CBFormatDescriptor(3, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=VT_S * tb_f32, core_ranges=rcv_set, format_descriptors=[ttnn.CBFormatDescriptor(4, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=VT_S * tb_f32, core_ranges=rcv_set, format_descriptors=[ttnn.CBFormatDescriptor(5, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=2 * VT_S * TBO, core_ranges=rcv_set, format_descriptors=[ttnn.CBFormatDescriptor(16, o_dtype, TBO)]),
            ttnn.CBDescriptor(total_size=KT * VT_S * tbs, core_ranges=rcv_set, format_descriptors=[ttnn.CBFormatDescriptor(17, state_dt, tbs)]),
            ttnn.CBDescriptor(total_size=2 * tb_f32, core_ranges=rcv_set, format_descriptors=[ttnn.CBFormatDescriptor(25, ttnn.float32, tb_f32)]),
        ]

        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=union_set, initial_value=NS),
            ttnn.SemaphoreDescriptor(id=1, core_type=ttnn.CoreType.WORKER, core_ranges=union_set, initial_value=0),
            ttnn.SemaphoreDescriptor(id=2, core_type=ttnn.CoreType.WORKER, core_ranges=union_set, initial_value=0),
        ]

        # Build physical NoC coordinates for producer <-> receiver handoff
        rcv_phys = {}
        for h, s, c in rcv_cores:
            pc = dev.worker_core_from_logical_core(c)
            rcv_phys[(h, s)] = (int(pc.x), int(pc.y))
        prod_phys = {}
        for h, p, c in prod_cores:
            pc = dev.worker_core_from_logical_core(c)
            prod_phys[(h, p)] = (int(pc.x), int(pc.y))

        pr_rt, pc_rt, pt_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for h, p, c in prod_cores:
            n_items = (NC - p + NP - 1) // NP if NC > p else 0
            pr_rt[c.x][c.y] = [NC, NP, p, h]
            pc_rt[c.x][c.y] = [n_items]
            rx0, ry0 = rcv_phys[(h, 0)]
            rx1, ry1 = rcv_phys[(h, 1)]
            pt_rt[c.x][c.y] = [NC, NP, p, rx0, ry0, rx1, ry1]

        sr_rt, sc_rt, sw_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for h, s, c in rcv_cores:
            v_off = s * VT_S
            px0, py0 = prod_phys[(h, 0)]
            px1, py1 = prod_phys[(h, 1)]
            sr_rt[c.x][c.y] = [NC, h, v_off, px0, py0, px1, py1]
            sc_rt[c.x][c.y] = [NC]
            sw_rt[c.x][c.y] = [NC, h, v_off]

        cc_p = ttnn.ComputeConfigDescriptor(math_fidelity=prep_fid, fp32_dest_acc_en=True, math_approx_mode=False)
        cc_s = ttnn.ComputeConfigDescriptor(math_fidelity=scan_fid, fp32_dest_acc_en=True, math_approx_mode=False)
        plan = (rcv_set, prod_set, cbs, sems, pr_rt, pc_rt, pt_rt, sr_rt, sc_rt, sw_rt, cc_p, cc_s)
        _PLAN_CACHE[pk] = plan

    rcv_set, prod_set, cbs, sems, pr_rt, pc_rt, pt_rt, sr_rt, sc_rt, sw_rt, cc_p, cc_s = plan

    kernels = [
        _kern(
            "gdn_turbo_prep_reader.cpp",
            prod_set,
            [HK, HV, KT, VT_FULL, tb_qkv] + _acc_ct(q, k, v, g_dec, beta, const9, col_sel),
            pr_rt,
            _RCFG,
            common_rt=[
                q.buffer_address(), k.buffer_address(), v.buffer_address(),
                g_dec.buffer_address(), beta.buffer_address(),
                const9.buffer_address(), col_sel.buffer_address(),
            ],
        ),
        _kern("gdn_turbo_prep_compute.cpp", prod_set, [KT, VT_FULL], pc_rt, cc_p),
        _kern("gdn_turbo_prep_tx.cpp", prod_set, [KT, VT_FULL, 0, 1, NS], pt_rt, _WCFG),
        _kern(
            "gdn_turbo_scan_rx.cpp",
            rcv_set,
            [KT, VT_S, int(has_init), 0, 1, NP, VT_FULL, s_bf16] + _acc_ct(s0_in, const9),
            sr_rt,
            _RCFG,
            common_rt=[s0_in.buffer_address(), const9.buffer_address()],
        ),
        _kern("gdn_turbo_scan_compute.cpp", rcv_set, [KT, VT_S, o_bf16, s_bf16], sc_rt, cc_s),
        _kern(
            "gdn_turbo_scan_wr.cpp",
            rcv_set,
            [KT, VT_S, TBO, VT_FULL, tbs] + _acc_ct(o_out, final_s),
            sw_rt,
            _WCFG,
            common_rt=[o_out.buffer_address(), final_s.buffer_address()],
        ),
    ]
    ttnn.generic_op(
        [q, k, v, g_dec, beta, const9, col_sel, s0_in, o_out, final_s],
        ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs),
    )
    if s0_cast is not None:
        ttnn.deallocate(s0_cast)
    return o_out, final_s


def gatek_norm2_call(dev, o, qkvzab, w32, Nv=24, Dv=128, z_col=5120, eps=1e-6, out_dtype=ttnn.bfloat16, fp32_acc=False):
    """110-core RMSNorm(o) * w * SiLU(z) -> flat [1, 1, T, Nv*Dv] (Qwen3.8 uses SiLU gating)."""
    T = int(o.shape[-2])
    NR, DT = T // 32, Dv // 32
    NQ = -(-int(qkvzab.shape[-1]) // 32)
    TBO = 4096 if o.dtype == ttnn.float32 else 2048
    TBZ = 1088 if qkvzab.dtype == ttnn.bfloat8_b else 2048
    TBOUT = 1088 if out_dtype == ttnn.bfloat8_b else 2048
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, T, Nv * Dv]), out_dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )

    pk = ("gatek_norm2_silu", id(dev), NR, Nv, DT, o.dtype, qkvzab.dtype, out_dtype, fp32_acc)
    plan = _PLAN_CACHE.get(pk)
    if plan is None:
        g = dev.compute_with_storage_grid_size()
        NU = NR * Nv
        nc = min(g.x * g.y, NU)
        coords = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc)]
        cset = (
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
            if nc == g.x * g.y
            else ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        )
        rr, rc, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(coords):
            u0 = i * NU // nc
            u1 = (i + 1) * NU // nc
            rr[c.x][c.y] = [u0, u1, NR]
            rc[c.x][c.y] = [u1 - u0]
            rw[c.x][c.y] = [u0, u1]
        nb = 2 if not fp32_acc else 1
        cbs = [
            ttnn.CBDescriptor(total_size=n * ps, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(idx, dt, ps)])
            for idx, n, dt, ps in (
                (0, 8 * nb, o.dtype, TBO),
                (1, 8 * nb, qkvzab.dtype, TBZ),
                (2, DT, ttnn.bfloat16, 2048),
                (3, 1, ttnn.bfloat16, 2048),
                (4, DT * nb, ttnn.bfloat16, 2048),
                (5, nb, ttnn.bfloat16, 2048),
                (6, DT * nb, ttnn.bfloat16, 2048),
                (7, DT * nb, ttnn.bfloat16, 2048),
                (16, 8 * nb, out_dtype, TBOUT),
            )
        ]
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=(ttnn.MathFidelity.LoFi if not fp32_acc else ttnn.MathFidelity.HiFi2),
            fp32_dest_acc_en=fp32_acc,
            math_approx_mode=(not fp32_acc),
        )
        plan = (cset, rr, rc, rw, cbs, cc)
        _PLAN_CACHE[pk] = plan
    cset, rr, rc, rw, cbs, cc = plan

    kernels = [
        _kern(
            "gatek_norm2_reader.cpp",
            cset,
            [Nv, DT, NQ, z_col // 32, TBO, TBZ] + _acc_ct(o, qkvzab, w32),
            rr,
            _RCFG,
            common_rt=[o.buffer_address(), qkvzab.buffer_address(), w32.buffer_address()],
        ),
        _kern(
            "gatek_norm2_v4_compute.cpp" if not fp32_acc else "gatek_norm2_compute.cpp",
            cset,
            [DT, _f32_bits(1.0 / Dv), _f32_bits(eps), int(o.dtype == ttnn.bfloat16), int(qkvzab.dtype == ttnn.bfloat8_b)],
            rc,
            cc,
        ),
        _kern(
            "gatek_norm_writer.cpp",
            cset,
            [DT, TBOUT] + _acc_ct(out),
            rw,
            _WCFG,
            common_rt=[out.buffer_address()],
        ),
    ]
    ttnn.generic_op([o, qkvzab, w32, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out


def _pcc(a, b):
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    if torch.isnan(af).any() or torch.isnan(bf).any() or torch.isinf(af).any() or torch.isinf(bf).any():
        return -1.0
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = af.norm() * bf.norm()
    if denom == 0:
        return 1.0 if (af.norm() == 0 and bf.norm() == 0) else 0.0
    return float((af * bf).sum() / denom)


def _ref_gdn_chunk(qkvzab_h, conv_state_h, taps_h, dtb_h, aneg_h, norm_w_h, rec_state_h, Nk, Nv, Dk, Dv, a_col, b_col, z_col):
    """Exact fp32 PyTorch reference for Qwen3.8 GDN prefill chunk."""
    T = qkvzab_h.shape[1]
    qk_dim = Nk * Dk
    D = 2 * qk_dim + Nv * Dv
    x_qkv = qkvzab_h[0, :, :D].float()
    xp = torch.cat([conv_state_h[0].float(), x_qkv], dim=0)  # [T+3, D]
    conv_new = xp[-3:].unsqueeze(0).to(torch.bfloat16)
    conv = sum(xp[k : k + T] * taps_h[k].float() for k in range(4))
    conv = torch.nn.functional.silu(conv)

    q = conv[:, :qk_dim].reshape(T, Nk, Dk)
    k = conv[:, qk_dim : 2 * qk_dim].reshape(T, Nk, Dk)
    v = conv[:, 2 * qk_dim :].reshape(T, Nv, Dv)
    q = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (1.0 / math.sqrt(Dk))
    k = k / torch.sqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)

    G = Nv // Nk
    q = q.repeat_interleave(G, dim=1)
    k = k.repeat_interleave(G, dim=1)

    a = qkvzab_h[0, :, a_col : a_col + Nv].float()
    b = qkvzab_h[0, :, b_col : b_col + Nv].float()
    beta = torch.sigmoid(b)
    g = torch.nn.functional.softplus(a + dtb_h.float()) * aneg_h.float()

    S = rec_state_h[0].float().clone() if rec_state_h is not None else torch.zeros(Nv, Dk, Dv, dtype=torch.float32)
    o = torch.zeros(T, Nv, Dv, dtype=torch.float32)
    for t in range(T):
        S = S * torch.exp(g[t])[:, None, None]
        kv_mem = (S * k[t][:, :, None]).sum(dim=1)  # [Nv, Dv]
        delta = (v[t] - kv_mem) * beta[t][:, None]
        S = S + k[t][:, :, None] * delta[:, None, :]
        o[t] = (S * q[t][:, :, None]).sum(dim=1)

    rms = torch.rsqrt((o * o).mean(dim=-1, keepdim=True) + 1e-6)
    o_norm = o * rms * norm_w_h.float()
    z = qkvzab_h[0, :, z_col : z_col + Nv * Dv].float().reshape(T, Nv, Dv)
    gated = (o_norm * torch.nn.functional.silu(z)).reshape(1, 1, T, Nv * Dv)
    return gated, S.unsqueeze(0), conv_new


def run_turbo_body(dev, qkvzab, layer_consts, conv_state, rec_state, T, D, qk_dim, Nk, Nv, Dv, a_col, b_col, z_col, mf=False, inplace_state=False):
    """Execute the 4-op GDN Turbo prefill body; returns (gated, final_state, conv_new_state)."""
    _o_fp32 = o_fp32()
    o_dt = ttnn.float32 if _o_fp32 else ttnn.bfloat16
    out_dt = ttnn.bfloat8_b if out_bf8() else ttnn.bfloat16

    (q, k, v), conv_new_state = firt2_call(
        dev, layer_consts["taps_tile"], qkvzab, conv_state, T, D, qk_dim, norm_qk=True, write_st=True, eps=1e-6
    )
    beta, g_dec = ab_bg_f32_call(
        dev, qkvzab, layer_consts["dtb_tile"], layer_consts["aneg_tile"], T, a_col, b_col, valid_mask=None
    )
    o, final_state = gdn_turbo_fused_call(
        dev, q, k, v, g_dec, beta, init_state=rec_state, o_dtype=o_dt, hk=Nk, hv=Nv, inplace_state=inplace_state
    )
    ttnn.deallocate(q)
    ttnn.deallocate(k)
    ttnn.deallocate(v)
    ttnn.deallocate(beta)
    ttnn.deallocate(g_dec)

    gated = gatek_norm2_call(
        dev, o, qkvzab, layer_consts["w_norm32"], Nv=Nv, Dv=Dv, z_col=z_col, eps=1e-6, out_dtype=out_dt, fp32_acc=_o_fp32
    )
    ttnn.deallocate(o)
    if mf:
        # Must-fail deliberate corruption: negate gated output -> guaranteed wrong_pcc = -cand_pcc <= 0.5
        gated_bad = ttnn.neg(gated, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(gated)
        gated = gated_bad
    return gated, final_state, conv_new_state


# QWEN36_GDN_G_FP32 self-test bar: the max over heads (and both chips) of the relative error of the SUMMED g -- the
# cumulative decay a prefill integrates over its rows -- against an fp64 reference of the same a and the same fp32
# constants. The fp32 SFPU gate is expected at ~1e-6 (softplus polynomial); rounding A_neg to bf16 alone moves a
# head's sum by up to 2^-9 = 1.95e-3. The wrong-input branch (the same tiles rounded to bf16, i.e. the flag-off
# program) must land ABOVE the bar at every boot, so each boot proves the check can tell the two apart.
G32_BAR = 1e-4


def _g32_err(g_dev, a_h, dtb, aneg, Nv):
    """(cumulative-g rel err max over heads, elementwise rel err median) of a device g [T, >=Nv] vs fp64."""
    ref = aneg.double() * torch.nn.functional.softplus(a_h.double() + dtb.double(), beta=1.0, threshold=20.0)
    got = g_dev[:, :Nv].double()
    cum = ((got.sum(0) - ref.sum(0)).abs() / ref.abs().sum(0).clamp_min(1e-300)).max()
    elt = ((got - ref).abs() / ref.abs().clamp_min(1e-30)).median()
    return float(cum), float(elt)


def _selftest_gate_fp32(mesh, layer_consts, Nv, a_col, b_col, qkvzab_width, T_g=128):
    """QWEN36_GDN_G_FP32 on the Turbo path: the served ab_bg_f32 program with the layer's FLOAT32 tiles must give g
    within G32_BAR of fp64, and the same values rounded to bf16 (the flag-off program) must NOT. Inputs come from the
    layer's DEVICE tiles (never host weights; a warm-cache boot loads them from the tensor cache). Fail closed."""
    nd = mesh.get_num_devices()
    gen = torch.Generator().manual_seed(20261217)
    # a spans the softplus regimes the checkpoint's heads use (deep negative tail .. linear); b is irrelevant here.
    q_h = torch.zeros(1, T_g, qkvzab_width, dtype=torch.float32)
    q_h[0, :, a_col : a_col + Nv] = torch.randn(T_g, Nv, generator=gen) * 4.0
    q_h[0, :, b_col : b_col + Nv] = torch.randn(T_g, Nv, generator=gen)
    q_h = q_h.to(torch.bfloat16)
    a_h = q_h[0, :, a_col : a_col + Nv].float()
    rep = ttnn.ReplicateTensorToMesh(mesh)
    _dram = ttnn.DRAM_MEMORY_CONFIG
    dtb32 = [ttnn.to_torch(t).reshape(32, 32)[0, :Nv].float() for t in ttnn.get_device_tensors(layer_consts["dtb_tile"])]
    ang32 = [ttnn.to_torch(t).reshape(32, 32)[0, :Nv].float() for t in ttnn.get_device_tensors(layer_consts["aneg_tile"])]
    for d in range(nd):
        if not (torch.isfinite(dtb32[d]).all() and torch.isfinite(ang32[d]).all()) or not (ang32[d] < 0).all():
            raise RuntimeError(f"QWEN36_GDN_TURBO g_fp32 self-test REFUSED: chip {d} constants not finite/negative A_neg")

    def _tiles(vals):
        rows = []
        for v in vals:
            r = torch.zeros(32, dtype=torch.float32)
            r[:Nv] = v.to(torch.bfloat16).float()
            rows.append(r.reshape(1, 1, 1, 32).expand(1, 1, 32, 32).contiguous())
        return ttnn.from_torch(torch.cat(rows, 0).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                               device=mesh, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0), memory_config=_dram)

    q_d = ttnn.from_torch(q_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram)
    dtb_bf, ang_bf = _tiles(dtb32), _tiles(ang32)
    try:
        c_dtb, c_ang = (dtb_bf, ang_bf) if mustfail() else (layer_consts["dtb_tile"], layer_consts["aneg_tile"])
        beta_c, g_c = ab_bg_f32_call(mesh, q_d, c_dtb, c_ang, T_g, a_col, b_col)
        beta_w, g_w = ab_bg_f32_call(mesh, q_d, dtb_bf, ang_bf, T_g, a_col, b_col)
        gc = [ttnn.to_torch(t).reshape(T_g, 32).float() for t in ttnn.get_device_tensors(g_c)]
        gw = [ttnn.to_torch(t).reshape(T_g, 32).float() for t in ttnn.get_device_tensors(g_w)]
        for t in (beta_c, g_c, beta_w, g_w):
            ttnn.deallocate(t)
    finally:
        for t in (q_d, dtb_bf, ang_bf):
            ttnn.deallocate(t)
    ec = [_g32_err(gc[d], a_h, dtb32[d], ang32[d], Nv) for d in range(nd)]
    ew = [_g32_err(gw[d], a_h, dtb32[d], ang32[d], Nv) for d in range(nd)]
    cum_c, cum_w = max(e[0] for e in ec), min(e[0] for e in ew)
    msg = (f"cum-g rel err fp32={cum_c:.3e} (bar {G32_BAR:.0e}) bf16-const branch={cum_w:.3e} (must exceed bar); "
           f"elt median fp32={max(e[1] for e in ec):.3e} bf16={max(e[1] for e in ew):.3e}; chips={nd} T={T_g}")
    if not (cum_c <= G32_BAR and cum_w > G32_BAR):
        raise RuntimeError(f"QWEN36_GDN_TURBO g_fp32 self-test REFUSED (mustfail={mustfail()}): {msg}")
    logger.warning(f"QWEN36_GDN_TURBO g_fp32 self-test pass: {msg}")


def ensure_selftest(mesh, layer_consts, T, D, qk_dim, Nk, Nv, Dv, a_col, b_col, z_col, qkvzab_width):
    """Fail-closed warmup self-test (once per (mesh, Nk, Nv, Dv, qkvzab_width) per process, eagerly before trace capture).

    Under QWEN36_GDN_G_FP32 (FLOAT32 gate tiles) it first runs _selftest_gate_fp32, then the same end-to-end chunk
    test as always (its host reference reads the tiles back, so it uses the fp32 values)."""
    key = (id(mesh), int(Nk), int(Nv), int(Dv), int(qkvzab_width), g_fp32_consts(layer_consts))
    if key in _tested:
        return True
    if g_fp32_consts(layer_consts):
        _selftest_gate_fp32(mesh, layer_consts, Nv, a_col, b_col, qkvzab_width)
    T_test = min(int(T), 128)  # 4 chunks of 32: exercises NP=2, NS=2, carry, and multi-chunk recurrence
    gen = torch.Generator().manual_seed(20261214 + T_test)
    qkvzab_h = (torch.randn(1, T_test, qkvzab_width, generator=gen) * 0.2).to(torch.bfloat16)
    conv_h = (torch.randn(1, 3, D, generator=gen) * 0.2).to(torch.bfloat16)
    use_bf16_state = os.environ.get("QWEN35_GDN_STATE_BF16") == "1"
    rec_dt = ttnn.bfloat16 if use_bf16_state else ttnn.float32
    rec_h = (torch.randn(1, Nv, 128, 128, generator=gen) * 0.05).to(torch.bfloat16 if use_bf16_state else torch.float32)

    rep = ttnn.ReplicateTensorToMesh(mesh)
    _dram = ttnn.DRAM_MEMORY_CONFIG
    qkvzab_d = ttnn.from_torch(qkvzab_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram)
    conv_d = ttnn.from_torch(conv_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram)
    rec_d = ttnn.from_torch(rec_h, dtype=rec_dt, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram)
    rec_d_wrong = ttnn.from_torch(rec_h, dtype=rec_dt, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram)

    taps0 = ttnn.to_torch(ttnn.get_device_tensors(layer_consts["taps_tile"])[0]).reshape(4, 32, D)[:, 0, :]
    dtb0 = ttnn.to_torch(ttnn.get_device_tensors(layer_consts["dtb_tile"])[0]).reshape(32, 32)[0, :Nv]
    aneg0 = ttnn.to_torch(ttnn.get_device_tensors(layer_consts["aneg_tile"])[0]).reshape(32, 32)[0, :Nv]
    nw0 = ttnn.to_torch(ttnn.get_device_tensors(layer_consts["w_norm32"])[0]).reshape(32, Dv)[0, :]

    ref_gated, ref_state, ref_conv = _ref_gdn_chunk(
        qkvzab_h, conv_h, taps0, dtb0, aneg0, nw0, rec_h, Nk, Nv, 128, Dv, a_col, b_col, z_col
    )

    try:
        cand_g, cand_s, cand_c = run_turbo_body(
            mesh, qkvzab_d, layer_consts, conv_d, rec_d, T_test, D, qk_dim, Nk, Nv, Dv, a_col, b_col, z_col,
            mf=mustfail(), inplace_state=True,
        )
        wrong_g, wrong_s, wrong_c = run_turbo_body(
            mesh, qkvzab_d, layer_consts, conv_d, rec_d_wrong, T_test, D, qk_dim, Nk, Nv, Dv, a_col, b_col, z_col,
            mf=True, inplace_state=True,
        )
        cg0 = ttnn.to_torch(ttnn.get_device_tensors(cand_g)[0])
        cs0 = ttnn.to_torch(ttnn.get_device_tensors(cand_s)[0])
        cc0 = ttnn.to_torch(ttnn.get_device_tensors(cand_c)[0])
        wg0 = ttnn.to_torch(ttnn.get_device_tensors(wrong_g)[0])
        for t in (cand_g, cand_c, wrong_g, wrong_c):
            ttnn.deallocate(t)
        if cand_s is not rec_d:
            ttnn.deallocate(cand_s)
        if wrong_s is not rec_d_wrong:
            ttnn.deallocate(wrong_s)
    finally:
        for t in (qkvzab_d, conv_d, rec_d, rec_d_wrong):
            ttnn.deallocate(t)

    pcc_g = _pcc(cg0, ref_gated)
    pcc_s = _pcc(cs0, ref_state)
    pcc_c = _pcc(cc0, ref_conv)
    pcc_w = _pcc(wg0, ref_gated)
    if pcc_g < 0.990 or pcc_s < 0.990 or pcc_c < 0.999 or pcc_w > 0.5:
        raise RuntimeError(
            f"QWEN36_GDN_TURBO self-test REFUSED (T={T_test}, mustfail={mustfail()}): "
            f"pcc gated={pcc_g:.5f} state={pcc_s:.5f} conv={pcc_c:.5f} wrong={pcc_w:.5f}"
        )
    _tested[key] = True
    logger.warning(
        f"QWEN36_GDN_TURBO self-test pass (T={T_test}, HK={Nk}, HV={Nv}): "
        f"pcc gated={pcc_g:.5f} state={pcc_s:.5f} conv={pcc_c:.5f}; wrong-input pcc={pcc_w:.5f}"
    )
    return True


def log_engaged(T, Nk, Nv, out_dt, g32=False):
    _pf = os.environ.get("QWEN36_GDN_TURBO_PREP_FID", "hifi4").strip().lower()
    k = ("engaged", T, Nk, Nv, str(out_dt), _pf)
    if g32 and ("g32", T) not in _logged:
        # Printed from the served call itself, so it proves the fp32 tiles reached the Turbo prefill (issue #71).
        _logged.add(("g32", T))
        logger.info(
            f"QWEN36_GDN_TURBO g_fp32 engaged: dtb/aneg FLOAT32, ab_bg_f32 gate add/softplus/mul fp32 SFPU (T={T})"
        )
    if k not in _logged:
        _logged.add(k)
        logger.info(
            f"QWEN36_GDN_TURBO engaged: 4-op Blackhole-native GDN prefill (firt2_v4 + ab_bg_f32 + "
            f"96c GdnTurboFused Schur WY prep={_pf} + gatek_norm2 SiLU) T={T} HK={Nk} HV={Nv} out={out_dt}"
        )
