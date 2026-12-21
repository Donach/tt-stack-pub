# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""QWEN36_PREFILL_ATTN_GATE_FUSE=1: fuse attention prefill concat_heads + sigmoid(gate) * attn into
one 110-core ttnn.generic_op (no image rebuild, bitwise exact vs nlp_concat_heads + sigmoid + mul).

Replaces 3 ops per attention layer (48 ops/chunk across 16 attention layers) and eliminates two
intermediate DRAM/L1 round-trips per layer.

NO ttsim number is a performance number.
"""

import os
from pathlib import Path

import torch
import ttnn
from loguru import logger

ENV = "QWEN36_PREFILL_ATTN_GATE_FUSE"
MUSTFAIL_ENV = ENV + "_MUSTFAIL"
OUT_BF8_ENV = "QWEN36_PREFILL_ATTN_GATE_BF8"
_MODE = os.environ.get(ENV, "0")
if _MODE not in ("0", "1"):
    raise RuntimeError(f"{ENV} must be 0 or 1; got {_MODE!r}")
_MF = os.environ.get(MUSTFAIL_ENV, "0")
if _MF not in ("0", "1"):
    raise RuntimeError(f"{MUSTFAIL_ENV} must be 0 or 1; got {_MF!r}")
if _MF == "1" and _MODE != "1":
    raise RuntimeError(f"{MUSTFAIL_ENV}=1 needs {ENV}=1")
_BF8 = os.environ.get(OUT_BF8_ENV, "0")
if _BF8 not in ("0", "1"):
    raise RuntimeError(f"{OUT_BF8_ENV} must be 0 or 1; got {_BF8!r}")

TILE = 32
BF16_TILE = 2048
BF8_TILE = 1088
N_PER = 4
_KDIR = Path(__file__).resolve().parent.parent / "kernels" / "attn_pf_gate"
_SRC = {}
_tested = {}
_logged = set()


def enabled():
    return _MODE == "1"


def mustfail():
    return _MF == "1"


def _src(name):
    if name not in _SRC:
        _SRC[name] = (_KDIR / name).read_text()
    return _SRC[name]


def _shape(t):
    return [int(x) for x in t.shape]


def _check(attn, gate_flat, NH, HD):
    sa, sg = _shape(attn), _shape(gate_flat)
    if len(sa) != 4 or sa[0] != 1 or sa[1] != NH or sa[3] != HD:
        raise RuntimeError(f"{ENV}: attn {sa}, expected [1, {NH}, S, {HD}]")
    S = sa[2]
    if S % TILE or HD % TILE:
        raise RuntimeError(f"{ENV}: S={S} HD={HD} must be tile multiples")
    if len(sg) == 3:
        ok_g = sg == [1, S, NH * HD]
    elif len(sg) == 4:
        ok_g = sg == [1, 1, S, NH * HD]
    else:
        ok_g = False
    if not ok_g:
        raise RuntimeError(f"{ENV}: gate_flat {sg}, expected [1, 1, {S}, {NH * HD}]")
    if attn.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b) or gate_flat.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b):
        raise RuntimeError(f"{ENV}: expected bf16/bf8_b inputs, got {attn.dtype}, {gate_flat.dtype}")
    if attn.layout != ttnn.TILE_LAYOUT or gate_flat.layout != ttnn.TILE_LAYOUT:
        raise RuntimeError(f"{ENV}: expected TILE inputs")
    for n, t in (("attn", attn), ("gate_flat", gate_flat)):
        if t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise RuntimeError(f"{ENV}: {n} must be interleaved, got {t.memory_config()}")
    return S


def _run(attn, gate_flat, NH, HD, out_mc, mf=False, out_bf8=False):
    S = _check(attn, gate_flat, NH, HD)
    dev = attn.device()
    ST, WT = S // TILE, HD // TILE
    total_tiles = ST * NH * WT
    g = dev.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    nc = min(total_tiles, gx * gy)
    crs = ttnn.num_cores_to_corerangeset(nc, ttnn.CoreCoord(gx, gy), True)

    out_dtype = ttnn.bfloat8_b if out_bf8 else ttnn.bfloat16
    out_tb = BF8_TILE if out_bf8 else BF16_TILE
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, S, NH * HD]), out_dtype, ttnn.TILE_LAYOUT, dev, out_mc
    )
    CB_A, CB_G, CB_SIG, CB_OUT = 0, 1, 2, 16
    depth = 2 * N_PER

    def _cb(idx, n, fmt=ttnn.bfloat16, ps=BF16_TILE):
        return ttnn.CBDescriptor(
            total_size=n * ps,
            core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=ps)],
        )

    a_tb = BF8_TILE if attn.dtype == ttnn.bfloat8_b else BF16_TILE
    g_tb = BF8_TILE if gate_flat.dtype == ttnn.bfloat8_b else BF16_TILE
    cbs = [
        _cb(CB_A, depth, attn.dtype, a_tb),
        _cb(CB_G, depth, gate_flat.dtype, g_tb),
        _cb(CB_SIG, N_PER),
        _cb(CB_OUT, depth, out_dtype, out_tb),
    ]
    acc = (
        list(ttnn.TensorAccessorArgs(attn).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(gate_flat).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    )
    aa, ga, ya = attn.buffer_address(), gate_flat.buffer_address(), out.buffer_address()
    rt0, rt1, rtc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    q, rem = divmod(total_tiles, nc)
    t0 = 0
    for i in range(nc):
        nt = q + (1 if i < rem else 0)
        cx, cy = i % gx, i // gx
        a = [aa, ga, ya, t0, nt, 1 if mf else 0]
        rt0[cx][cy] = a
        rt1[cx][cy] = a
        rtc[cx][cy] = [nt]
        t0 += nt

    cc = ttnn.ComputeConfigDescriptor()
    cc.math_fidelity = ttnn.MathFidelity.HiFi4
    cc.fp32_dest_acc_en = False
    cc.math_approx_mode = False

    def _k(name, ct, rt, cfg):
        return ttnn.KernelDescriptor(
            kernel_source=_src(name),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=crs,
            compile_time_args=ct,
            runtime_args=rt,
            config=cfg,
        )

    desc = ttnn.ProgramDescriptor(
        kernels=[
            _k("pf_gate_dm.cpp", [CB_A, CB_G, CB_OUT, N_PER, NH, WT, ST, 0, out_tb, a_tb, g_tb] + acc, rt0, ttnn.ReaderConfigDescriptor()),
            _k("pf_gate_dm.cpp", [CB_A, CB_G, CB_OUT, N_PER, NH, WT, ST, 1, out_tb, a_tb, g_tb] + acc, rt1, ttnn.WriterConfigDescriptor()),
            _k("pf_gate_compute.cpp", [CB_A, CB_G, CB_SIG, CB_OUT, N_PER], rtc, cc),
        ],
        semaphores=[],
        cbs=cbs,
    )
    ttnn.generic_op([attn, gate_flat, out], desc)
    return out


def ensure_selftest(mesh, S, NH, HD):
    key = (id(mesh), int(NH), int(HD))
    if key in _tested:
        return True
    S_test = min(int(S), 128)
    gen = torch.Generator().manual_seed(20261214 + S_test)
    a_h = (torch.randn(1, NH, S_test, HD, generator=gen) * 0.5).to(torch.bfloat16)
    g_h = (torch.randn(1, 1, S_test, NH * HD, generator=gen) * 0.5).to(torch.bfloat16)
    rep = ttnn.ReplicateTensorToMesh(mesh)
    _dram = ttnn.DRAM_MEMORY_CONFIG
    a_d = ttnn.from_torch(a_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram)
    g_d = ttnn.from_torch(g_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram)
    try:
        ref_c = ttnn.experimental.nlp_concat_heads(a_d, memory_config=_dram)
        ref_s = ttnn.sigmoid(g_d, memory_config=_dram)
        ref_y = ttnn.multiply(ref_c, ref_s, memory_config=_dram)
        cand_y = _run(a_d, g_d, NH, HD, _dram, mf=mustfail())
        wrong_y = _run(a_d, g_d, NH, HD, _dram, mf=True)

        diff_c, diff_w = 0, 0
        for r, c, w in zip(ttnn.get_device_tensors(ref_y), ttnn.get_device_tensors(cand_y), ttnn.get_device_tensors(wrong_y)):
            rt = ttnn.to_torch(r).contiguous().view(torch.int16)
            ct = ttnn.to_torch(c).contiguous().view(torch.int16)
            wt = ttnn.to_torch(w).contiguous().view(torch.int16)
            diff_c += int((rt != ct).sum())
            diff_w += int((rt != wt).sum())
        for t in (ref_c, ref_s, ref_y, cand_y, wrong_y):
            ttnn.deallocate(t)
    finally:
        ttnn.deallocate(a_d)
        ttnn.deallocate(g_d)

    if diff_c != 0 or diff_w == 0:
        raise RuntimeError(
            f"QWEN36_PREFILL_ATTN_GATE_FUSE self-test REFUSED (S={S_test}, mustfail={mustfail()}): "
            f"bitdiff cand={diff_c} (must be 0), wrong={diff_w} (must be >0)"
        )
    _tested[key] = True
    logger.warning(
        f"QWEN36_PREFILL_ATTN_GATE_FUSE self-test exact (S={S_test}, NH={NH}, HD={HD}): "
        f"bitwise equal on every device; wrong-input rung differs in {diff_w} elements"
    )
    return True


def run(attn, gate_flat, NH, HD, out_mc=None):
    S = _check(attn, gate_flat, NH, HD)
    ensure_selftest(attn.device(), S, NH, HD)
    bf8 = _BF8 == "1"
    k = (S, NH, HD, bf8)
    if k not in _logged:
        _logged.add(k)
        logger.info(
            f"QWEN36_PREFILL_ATTN_GATE_FUSE engaged: 110-core fused concat_heads + sigmoid(gate) * attn "
            f"(3 ops -> 1) S={S} NH={NH} HD={HD} out={'bf8_b' if bf8 else 'bf16'}"
        )
    return _run(attn, gate_flat, NH, HD, out_mc or ttnn.DRAM_MEMORY_CONFIG, mf=mustfail(), out_bf8=bf8)
