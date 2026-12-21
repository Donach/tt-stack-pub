# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""QWEN36_PREFILL_QK_NORM_ROPE_FUSE=1: fuse prefill attention Q/K RMSNorm(1+w) + HF partial RoPE
(rope_dim=64) + optional bf8_b output into ONE 110-core ttnn.generic_op per tensor (Q and K).

Replaces 12 ops/layer (2 rms_norm + 8 slice/rotary/concat + 2 bf8 typecasts = 192 ops/chunk across
16 attention layers) with 2 ops/layer (32 ops/chunk) and eliminates ~700 MB/chunk of DRAM traffic.

NO ttsim number is a performance number.
"""

import os
import struct
from pathlib import Path

import torch
import ttnn
from loguru import logger

ENV = "QWEN36_PREFILL_QK_NORM_ROPE_FUSE"
MUSTFAIL_ENV = ENV + "_MUSTFAIL"
_MODE = os.environ.get(ENV, "0")
if _MODE not in ("0", "1"):
    raise RuntimeError(f"{ENV} must be 0 or 1; got {_MODE!r}")
_MF = os.environ.get(MUSTFAIL_ENV, "0")
if _MF not in ("0", "1"):
    raise RuntimeError(f"{MUSTFAIL_ENV} must be 0 or 1; got {_MF!r}")
if _MF == "1" and _MODE != "1":
    raise RuntimeError(f"{MUSTFAIL_ENV}=1 needs {ENV}=1")

TILE = 32
BF16_TB = 2048
BF8_TB = 1088
_KDIR = Path(__file__).resolve().parent.parent / "kernels" / "attn_pf_qknorm_rope"
_SRC = {}
_W32_CACHE = {}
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


def _f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _acc_ct(*ts):
    return [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]


def _rowrep_w(w_tt):
    """Row-replicate 1D/TILE norm weight [256] -> [1, 1, 32, 256] bf16 TILE once per weight tensor."""
    key = id(w_tt)
    if key not in _W32_CACHE:
        dev = w_tt.device()
        w0 = ttnn.to_torch(ttnn.get_device_tensors(w_tt)[0]).reshape(-1)[:256].to(torch.bfloat16)
        w32 = w0.reshape(1, 1, 1, 256).expand(1, 1, 32, 256).contiguous()
        _W32_CACHE[key] = ttnn.from_torch(
            w32,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    return _W32_CACHE[key]


def eligible(x, cos_tt, sin_tt, rope_dim):
    if not enabled():
        return False
    sx = [int(v) for v in x.shape]
    if len(sx) != 4 or sx[0] != 1 or sx[3] != 256 or sx[2] % TILE != 0 or rope_dim != 64:
        return False
    if x.dtype != ttnn.bfloat16 or cos_tt.dtype != ttnn.bfloat16 or sin_tt.dtype != ttnn.bfloat16:
        return False
    if x.layout != ttnn.TILE_LAYOUT or cos_tt.layout != ttnn.TILE_LAYOUT or sin_tt.layout != ttnn.TILE_LAYOUT:
        return False
    return True


def _run(x, w32, cos_tt, sin_tt, out_dtype, mf=False):
    dev = x.device()
    _, H, S, HD = [int(v) for v in x.shape]
    ST = S // TILE
    total_u = H * ST
    g = dev.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    nc = min(total_u, gx * gy)
    crs = ttnn.num_cores_to_corerangeset(nc, ttnn.CoreCoord(gx, gy), True)

    out_tb = BF8_TB if out_dtype == ttnn.bfloat8_b else BF16_TB
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, H, S, HD]), out_dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )

    def _cb(idx, n, fmt=ttnn.bfloat16, ps=BF16_TB):
        return ttnn.CBDescriptor(
            total_size=n * ps,
            core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(idx, fmt, ps)],
        )

    cbs = [
        _cb(0, 2 * 8),                  # CB_X
        _cb(1, 8),                      # CB_W
        _cb(2, 2 * 2),                  # CB_COS
        _cb(3, 2 * 2),                  # CB_SIN
        _cb(4, 1),                      # CB_ONES
        _cb(5, 8),                      # CB_SQ
        _cb(6, 1),                      # CB_INV
        _cb(7, 8),                      # CB_NORM
        _cb(8, 2),                      # CB_R01
        _cb(9, 2),                      # CB_TMP
        _cb(16, 2 * 8, out_dtype, out_tb),  # CB_OUT
    ]
    acc = _acc_ct(x, w32, cos_tt, sin_tt, out)
    common = [
        x.buffer_address(),
        w32.buffer_address(),
        cos_tt.buffer_address(),
        sin_tt.buffer_address(),
        out.buffer_address(),
    ]
    rt_dm, rt_c = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    q, rem = divmod(total_u, nc)
    u0 = 0
    for i in range(nc):
        nu = q + (1 if i < rem else 0)
        cx, cy = i % gx, i // gx
        rt_dm[cx][cy] = [u0, nu, 1 if mf else 0]
        rt_c[cx][cy] = [nu]
        u0 += nu

    cc = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=False,
        math_approx_mode=False,
    )

    def _k(name, ct, rt, cfg, crt=None):
        kw = dict(
            kernel_source=_src(name),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=crs,
            compile_time_args=ct,
            runtime_args=rt,
            config=cfg,
        )
        if crt is not None:
            kw["common_runtime_args"] = crt
        return ttnn.KernelDescriptor(**kw)

    desc = ttnn.ProgramDescriptor(
        kernels=[
            _k("qknorm_rope_dm.cpp", [BF16_TB, out_tb, ST, 0] + acc, rt_dm, ttnn.ReaderConfigDescriptor(), common),
            _k("qknorm_rope_dm.cpp", [BF16_TB, out_tb, ST, 1] + acc, rt_dm, ttnn.WriterConfigDescriptor(), common),
            _k("qknorm_rope_compute.cpp", [_f32_bits(1e-6), _f32_bits(1.0 / 256.0)], rt_c, cc),
        ],
        semaphores=[],
        cbs=cbs,
    )
    ttnn.generic_op([x, w32, cos_tt, sin_tt, out], desc)
    return out


def _pcc(a, b):
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    if torch.isnan(af).any() or torch.isnan(bf).any() or torch.isinf(af).any() or torch.isinf(bf).any():
        return -1.0
    af, bf = af - af.mean(), bf - bf.mean()
    d = af.norm() * bf.norm()
    return float((af * bf).sum() / d) if d != 0 else 0.0


def ensure_selftest(mesh, out_dtype):
    key = (id(mesh), out_dtype)
    if key in _tested:
        return True
    H, S, HD, RD = 4, 128, 256, 64
    gen = torch.Generator().manual_seed(202612149)
    x_h = (torch.randn(1, H, S, HD, generator=gen) * 0.5).to(torch.bfloat16)
    w_h = (1.0 + torch.randn(HD, generator=gen) * 0.1).to(torch.bfloat16)
    ang = torch.randn(1, 1, S, RD // 2, generator=gen)
    cos_h = torch.cat([torch.cos(ang), torch.cos(ang)], dim=-1).to(torch.bfloat16)
    sin_h = torch.cat([torch.sin(ang), torch.sin(ang)], dim=-1).to(torch.bfloat16)

    # Exact fp32 PyTorch reference
    xf = x_h.float()
    rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)
    xn = xf * rms * w_h.float()
    r0, r1 = xn[..., :32], xn[..., 32:64]
    c0, c1 = cos_h.float()[..., :32], cos_h.float()[..., 32:64]
    s0, s1 = sin_h.float()[..., :32], sin_h.float()[..., 32:64]
    ref = torch.cat([r0 * c0 - r1 * s0, r1 * c1 + r0 * s1, xn[..., 64:]], dim=-1)

    rep = ttnn.ReplicateTensorToMesh(mesh)
    _dram = ttnn.DRAM_MEMORY_CONFIG
    x_d = ttnn.from_torch(x_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram)
    w_d = ttnn.from_torch(
        w_h.reshape(1, 1, 1, HD).expand(1, 1, 32, HD).contiguous(),
        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram,
    )
    c_d = ttnn.from_torch(cos_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram)
    s_d = ttnn.from_torch(sin_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram)
    try:
        cand_d = _run(x_d, w_d, c_d, s_d, out_dtype, mf=mustfail())
        wrong_d = _run(x_d, w_d, c_d, s_d, out_dtype, mf=True)
        c0_t = ttnn.to_torch(ttnn.get_device_tensors(cand_d)[0])
        w0_t = ttnn.to_torch(ttnn.get_device_tensors(wrong_d)[0])
        ttnn.deallocate(cand_d)
        ttnn.deallocate(wrong_d)
    finally:
        for t in (x_d, w_d, c_d, s_d):
            ttnn.deallocate(t)

    pcc_c = _pcc(c0_t, ref)
    pcc_w = _pcc(w0_t, ref)
    if pcc_c < 0.998 or pcc_w > 0.95:
        raise RuntimeError(
            f"QWEN36_PREFILL_QK_NORM_ROPE_FUSE self-test REFUSED (out={out_dtype}, mustfail={mustfail()}): "
            f"pcc cand={pcc_c:.5f} (need >=0.998), wrong={pcc_w:.5f}"
        )
    _tested[key] = True
    logger.warning(
        f"QWEN36_PREFILL_QK_NORM_ROPE_FUSE self-test pass (out={out_dtype}): "
        f"pcc cand={pcc_c:.5f}; wrong-input pcc={pcc_w:.5f}"
    )
    return True


def prepare_weight(w_tt):
    return _rowrep_w(w_tt)


def run(x, w_tt, cos_tt, sin_tt, out_dtype):
    w32 = _rowrep_w(w_tt)
    ensure_selftest(x.device(), out_dtype)
    k = (tuple(int(v) for v in x.shape), out_dtype)
    if k not in _logged:
        _logged.add(k)
        logger.info(
            f"QWEN36_PREFILL_QK_NORM_ROPE_FUSE engaged: 110-core fused RMSNorm(1+w) + partial RoPE + "
            f"cast ({out_dtype}) shape={list(k[0])}"
        )
    return _run(x, w32, cos_tt, sin_tt, out_dtype, mf=mustfail())
