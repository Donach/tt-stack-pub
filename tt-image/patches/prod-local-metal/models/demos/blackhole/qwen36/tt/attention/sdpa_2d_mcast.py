# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""QWEN36_SDPA_2D_MCAST=1: 2D Rectangular K/V Multicast Chunked Causal SDPA for Qwen3.8-27B TP=2.

Why: today's QWEN36_SDPA_GQA_MCAST=1 shares K/V across the 6 GQA Q-heads within ONE q-chunk,
so all 8 q-chunks (S=2048, q_chunk=256) independently read the entire 0..200k paged KV cache from
DRAM (16 readers = 21.3 GB per 2k chunk at 200k, causing the -37.6% long-context prefill collapse).

What (pure ttnn.generic_op, JIT kernels in kernels/sdpa_2d_mcast/, no image rebuild):
  - KV head 0: dedicated reader+multicaster core (10, 0) reads each 256-token K/V chunk ONCE from
    paged DRAM and broadcasts it in ONE hardware 2D NoC multicast to the 10x5 rectangle (0,0)..(9,4)
    (48 active compute workers = 6 Q-heads x 8 q-chunks, plus 2 passive ack sinks).
  - KV head 1: dedicated reader+multicaster core (10, 5) reads ONCE and broadcasts to (0,5)..(9,9).
  - Cuts prefix KV DRAM traffic by 8x (21.3 GB -> 2.67 GB at 200k) and overlaps 100% of paged-DRAM
    reads with LoFi online FlashAttention-2 on 96 compute cores.

Gated on QWEN36_SDPA_2D_MCAST=1 (default OFF) with fail-closed warmup self-test + wrong-input rung.

NO ttsim number is a performance number.
"""

import math
import os
import struct
from pathlib import Path

import torch
import ttnn
from loguru import logger

ENV = "QWEN36_SDPA_2D_MCAST"
MUSTFAIL_ENV = ENV + "_MUSTFAIL"
_MODE = os.environ.get(ENV, "0")
if _MODE not in ("0", "1"):
    raise RuntimeError(f"{ENV} must be 0 or 1; got {_MODE!r}")
_MF = os.environ.get(MUSTFAIL_ENV, "0")
if _MF not in ("0", "1"):
    raise RuntimeError(f"{MUSTFAIL_ENV} must be 0 or 1; got {_MF!r}")
if _MF == "1" and _MODE != "1":
    raise RuntimeError(f"{MUSTFAIL_ENV}=1 needs {ENV}=1")

_KDIR = Path(__file__).resolve().parent.parent / "kernels" / "sdpa_2d_mcast"
_SRC = {}
_MASK_CACHE = {}
_PLAN_CACHE = {}
_tested = {}
_logged = set()

NUM_RECT_DESTS = 50  # 10 x 5 rectangle per KV head (48 active workers + 2 passive sinks)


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


def _mask_tiles(mesh):
    """2 bf16 tiles biased by -1.0f so add_tiles(ones, mask) adds exact 0 (tril) or -1e4 (triu)."""
    key = id(mesh)
    if key not in _MASK_CACHE:
        diag = torch.full((32, 32), -1e4 - 1.0, dtype=torch.bfloat16)
        diag = torch.tril(torch.full((32, 32), -1.0, dtype=torch.bfloat16)) + torch.triu(
            torch.full((32, 32), -1e4 - 1.0, dtype=torch.bfloat16), diagonal=1
        )
        full_neg = torch.full((32, 32), -1e4 - 1.0, dtype=torch.bfloat16)
        cat = torch.cat([diag, full_neg], dim=1).reshape(1, 1, 32, 64).contiguous()
        _MASK_CACHE[key] = ttnn.from_torch(
            cat,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    return _MASK_CACHE[key]


def eligible(q, k_paged, v_paged, S, chunk_start_idx):
    """True when the call matches Qwen3.8-27B TP=2 2048-token chunked SDPA geometry."""
    if not enabled():
        return False
    g = q.device().compute_with_storage_grid_size()
    if int(g.x) < 11 or int(g.y) < 10:
        return False
    if S != 2048 or (chunk_start_idx is not None and chunk_start_idx % 256 != 0):
        return False
    sq = [int(x) for x in q.shape]
    sk = [int(x) for x in k_paged.shape]
    if sq != [1, 12, 2048, 256] or sk[1] != 2 or sk[2] < 32 or (sk[2] % 32) != 0 or sk[3] != 256:
        return False
    if q.dtype not in (ttnn.bfloat8_b, ttnn.bfloat16):
        return False
    if k_paged.dtype != ttnn.bfloat8_b or v_paged.dtype not in (ttnn.bfloat4_b, ttnn.bfloat8_b):
        return False
    return True


def _run(q, k_paged, v_paged, page_table, chunk_start_idx, chunk_start_idx_tensor, scale, mf=False):
    dev = q.device()
    S = int(q.shape[2])
    NKV = int(k_paged.shape[1])
    block_size = int(k_paged.shape[2])
    HD = int(k_paged.shape[3])
    q_tb = 1088 if q.dtype == ttnn.bfloat8_b else 2048
    k_tb = 1088
    v_tb = 576 if v_paged.dtype == ttnn.bfloat4_b else 1088
    bf16_tb = 2048
    has_cs_tensor = chunk_start_idx_tensor is not None
    cs_in = chunk_start_idx_tensor if has_cs_tensor else page_table
    cs_static = 0 if has_cs_tensor else int(chunk_start_idx or 0)
    pt_bytes = int(page_table.shape[-1]) * 4
    mask_t = _mask_tiles(dev)

    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 12, S, HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )

    pk = ("sdpa_2d_mcast", id(dev), q.dtype, v_paged.dtype, has_cs_tensor, S, block_size, pt_bytes)
    plan = _PLAN_CACHE.get(pk)
    if plan is None:
        mcast_coords = [ttnn.CoreCoord(10, 0), ttnn.CoreCoord(10, 5)]
        rect0 = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 4))
        rect1 = ttnn.CoreRange(ttnn.CoreCoord(0, 5), ttnn.CoreCoord(9, 9))
        mcast_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in mcast_coords])
        worker_set = ttnn.CoreRangeSet([rect0, rect1])
        union_set = ttnn.CoreRangeSet([rect0, rect1] + [ttnn.CoreRange(c, c) for c in mcast_coords])

        # Physical bounding boxes for NOC_0 2D multicast (min corner -> max corner)
        rect_phys = []
        for ry_base in (0, 5):
            xs, ys = [], []
            for y in range(ry_base, ry_base + 5):
                for x in range(10):
                    p = dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                    xs.append(int(p.x))
                    ys.append(int(p.y))
            # Physical bounding boxes for NOC_1 2D multicast (max corner -> min corner)
            rect_phys.append((max(xs), max(ys), min(xs), min(ys)))

        mcast_phys = [dev.worker_core_from_logical_core(c) for c in mcast_coords]

        def _cb(idx, total_bytes, fmt, ps, crs):
            return ttnn.CBDescriptor(
                total_size=total_bytes,
                core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(idx, fmt, ps)],
            )

        pt_cb_bytes = ((pt_bytes + 31) // 32) * 32
        cbs = [
            # Union-declared K/V multicast destination CBs (identical base addr on multicaster & workers!)
            _cb(14, 2 * 64 * k_tb, ttnn.bfloat8_b, k_tb, union_set),
            _cb(15, 2 * 64 * v_tb, v_paged.dtype, v_tb, union_set),
            # Multicaster-only CBs
            _cb(0, 2 * 64 * k_tb, ttnn.bfloat8_b, k_tb, mcast_set),
            _cb(1, 2 * 64 * v_tb, v_paged.dtype, v_tb, mcast_set),
            _cb(2, pt_cb_bytes, ttnn.int32, pt_cb_bytes, mcast_set),
            _cb(3, 64, ttnn.int32, 64, mcast_set),
            # Worker-only CBs
            _cb(0, 64 * q_tb, q.dtype, q_tb, worker_set),
            _cb(1, 2 * bf16_tb, ttnn.bfloat16, bf16_tb, worker_set),
            _cb(2, 1 * bf16_tb, ttnn.bfloat16, bf16_tb, worker_set),
            _cb(3, 64, ttnn.int32, 64, worker_set),
            _cb(4, 64 * bf16_tb, ttnn.bfloat16, bf16_tb, worker_set),
            _cb(5, 64 * bf16_tb, ttnn.bfloat16, bf16_tb, worker_set),
            _cb(6, 64 * bf16_tb, ttnn.bfloat16, bf16_tb, worker_set),
            _cb(7, 64 * bf16_tb, ttnn.bfloat16, bf16_tb, worker_set),
            _cb(8, 8 * bf16_tb, ttnn.bfloat16, bf16_tb, worker_set),
            _cb(9, 8 * bf16_tb, ttnn.bfloat16, bf16_tb, worker_set),
            _cb(10, 8 * bf16_tb, ttnn.bfloat16, bf16_tb, worker_set),
            _cb(11, 8 * bf16_tb, ttnn.bfloat16, bf16_tb, worker_set),
            _cb(12, 8 * bf16_tb, ttnn.bfloat16, bf16_tb, worker_set),
            _cb(13, 8 * bf16_tb, ttnn.bfloat16, bf16_tb, worker_set),
            _cb(16, 64 * bf16_tb, ttnn.bfloat16, bf16_tb, worker_set),
            _cb(24, 1 * bf16_tb, ttnn.bfloat16, bf16_tb, worker_set),
        ]

        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=union_set, initial_value=NUM_RECT_DESTS),
            ttnn.SemaphoreDescriptor(id=1, core_type=ttnn.CoreType.WORKER, core_ranges=union_set, initial_value=NUM_RECT_DESTS),
            ttnn.SemaphoreDescriptor(id=2, core_type=ttnn.CoreType.WORKER, core_ranges=union_set, initial_value=0),
            ttnn.SemaphoreDescriptor(id=3, core_type=ttnn.CoreType.WORKER, core_ranges=union_set, initial_value=0),
        ]

        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.LoFi,
            fp32_dest_acc_en=False,
            math_approx_mode=False,
        )
        plan = (mcast_coords, mcast_set, worker_set, rect_phys, mcast_phys, cbs, sems, cc)
        _PLAN_CACHE[pk] = plan

    mcast_coords, mcast_set, worker_set, rect_phys, mcast_phys, cbs, sems, cc = plan

    mr_rt, ms_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for kv_h, c in enumerate(mcast_coords):
        rx0, ry0, rx1, ry1 = rect_phys[kv_h]
        mr_rt[c.x][c.y] = [kv_h, S, cs_static, pt_bytes]
        ms_rt[c.x][c.y] = [S, cs_static, rx0, ry0, rx1, ry1]

    wr_rt, wc_rt, ww_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for kv_h in range(2):
        ry_base = kv_h * 5
        mx, my = int(mcast_phys[kv_h].x), int(mcast_phys[kv_h].y)
        idx = 0
        for y in range(ry_base, ry_base + 5):
            for x in range(10):
                if idx < 48:
                    g_h = idx // 8
                    q_idx = idx % 8
                    q_head = kv_h * 6 + g_h
                    is_active = 1
                else:
                    q_head, q_idx, is_active = 0, 0, 0
                wr_rt[x][y] = [is_active, q_head, q_idx, S, cs_static, mx, my]
                wc_rt[x][y] = [is_active, q_idx, S, cs_static]
                ww_rt[x][y] = [is_active, q_head, q_idx, S, 1 if mf else 0]
                idx += 1

    def _k(name, crs, ct, rt, cfg, common_rt=None):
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
        return ttnn.KernelDescriptor(**kw)

    rcfg = ttnn.ReaderConfigDescriptor()
    wcfg = ttnn.WriterConfigDescriptor()

    kernels = [
        _k(
            "mcast_reader.cpp",
            mcast_set,
            [NKV, block_size // 32, HD // 32, k_tb, v_tb, int(has_cs_tensor)] + _acc_ct(k_paged, v_paged, page_table, cs_in),
            mr_rt,
            rcfg,
            common_rt=[k_paged.buffer_address(), v_paged.buffer_address(), page_table.buffer_address(), cs_in.buffer_address()],
        ),
        _k(
            "mcast_sender.cpp",
            mcast_set,
            [k_tb, v_tb, NUM_RECT_DESTS, 0, 1, 2, 3, int(has_cs_tensor)],
            ms_rt,
            wcfg,
        ),
        _k(
            "worker_reader.cpp",
            worker_set,
            [q_tb, 0, 1, 2, 3, int(has_cs_tensor)] + _acc_ct(q, mask_t, cs_in),
            wr_rt,
            rcfg,
            common_rt=[q.buffer_address(), mask_t.buffer_address(), cs_in.buffer_address()],
        ),
        _k(
            "worker_compute.cpp",
            worker_set,
            [_f32_bits(scale), int(has_cs_tensor)],
            wc_rt,
            cc,
        ),
        _k(
            "worker_writer.cpp",
            worker_set,
            [bf16_tb] + _acc_ct(out),
            ww_rt,
            wcfg,
            common_rt=[out.buffer_address()],
        ),
    ]
    ttnn.generic_op(
        [q, k_paged, v_paged, page_table, cs_in, mask_t, out],
        ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs),
    )
    return out


def _pcc(a, b):
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    if torch.isnan(af).any() or torch.isnan(bf).any() or torch.isinf(af).any() or torch.isinf(bf).any():
        return -1.0
    af, bf = af - af.mean(), bf - bf.mean()
    d = af.norm() * bf.norm()
    return float((af * bf).sum() / d) if d != 0 else 0.0


def ensure_selftest(mesh, v_dtype, scale, block_size=64):
    key = (id(mesh), v_dtype, block_size)
    if key in _tested:
        return True
    _mask_tiles(mesh)  # pre-populate mask cache eagerly before trace capture
    S, NH, NKV, HD, BS = 2048, 12, 2, 256, int(block_size)
    prefix_tokens = max(512, BS)  # tests BOTH non-causal prefix AND causal tail across >=2 pages!
    used_blocks = (prefix_tokens + S) // BS
    pt_cols = ((used_blocks + 31) // 32) * 32
    gen = torch.Generator().manual_seed(20261214)
    q_h = (torch.randn(1, NH, S, HD, generator=gen) * 0.2).to(torch.bfloat16)
    k_h = (torch.randn(used_blocks, NKV, BS, HD, generator=gen) * 0.2).to(torch.bfloat16)
    v_h = (torch.randn(used_blocks, NKV, BS, HD, generator=gen) * 0.2).to(torch.bfloat16)
    pt_h = torch.zeros((1, pt_cols), dtype=torch.int32)
    pt_h[0, :used_blocks] = torch.arange(used_blocks, dtype=torch.int32)

    rep = ttnn.ReplicateTensorToMesh(mesh)
    _dram = ttnn.DRAM_MEMORY_CONFIG
    q_d = ttnn.from_torch(q_h, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram)
    k_d = ttnn.from_torch(k_h, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram)
    v_d = ttnn.from_torch(v_h, dtype=v_dtype, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram)
    pt_d = ttnn.from_torch(pt_h, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=_dram)

    try:
        sdpa_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=mesh.compute_with_storage_grid_size(),
            exp_approx_mode=False,
            q_chunk_size=128,
            k_chunk_size=128,
        )
        ref_d = ttnn.transformer.chunked_scaled_dot_product_attention(
            input_tensor_q=q_d, input_tensor_k=k_d, input_tensor_v=v_d,
            page_table_tensor=pt_d, chunk_start_idx=prefix_tokens, program_config=sdpa_cfg,
        )
        cand_d = _run(q_d, k_d, v_d, pt_d, prefix_tokens, None, scale, mf=mustfail())
        wrong_d = _run(q_d, k_d, v_d, pt_d, prefix_tokens, None, scale, mf=True)

        ref0 = ttnn.to_torch(ttnn.get_device_tensors(ref_d)[0])
        cand0 = ttnn.to_torch(ttnn.get_device_tensors(cand_d)[0])
        wrong0 = ttnn.to_torch(ttnn.get_device_tensors(wrong_d)[0])
        for t in (ref_d, cand_d, wrong_d):
            ttnn.deallocate(t)
    finally:
        for t in (q_d, k_d, v_d, pt_d):
            ttnn.deallocate(t)

    pcc_c = _pcc(cand0, ref0)
    pcc_w = _pcc(wrong0, ref0)
    if pcc_c < 0.990 or pcc_w > 0.5:
        raise RuntimeError(
            f"QWEN36_SDPA_2D_MCAST self-test REFUSED (prefix={prefix_tokens}, S={S}, mustfail={mustfail()}): "
            f"pcc cand={pcc_c:.5f} (need >=0.990), wrong={pcc_w:.5f} (need <=0.5)"
        )
    _tested[key] = True
    logger.warning(
        f"QWEN36_SDPA_2D_MCAST self-test pass (prefix={prefix_tokens}, S={S}, V={v_dtype}): "
        f"pcc cand={pcc_c:.5f}; wrong-input pcc={pcc_w:.5f}"
    )
    return True


def run(q, k_paged, v_paged, page_table, chunk_start_idx, chunk_start_idx_tensor, scale):
    ensure_selftest(q.device(), v_paged.dtype, scale, block_size=int(k_paged.shape[2]))
    k = (q.dtype, v_paged.dtype, chunk_start_idx_tensor is not None)
    if k not in _logged:
        _logged.add(k)
        logger.info(
            f"QWEN36_SDPA_2D_MCAST engaged: 2D GQA x Q-chunk K/V multicast (2 dedicated readers -> "
            f"2x 10x5 rectangles, 96 compute cores, 8x prefix DRAM reduction) V={v_paged.dtype}"
        )
    return _run(q, k_paged, v_paged, page_table, chunk_start_idx, chunk_start_idx_tensor, scale, mf=mustfail())
