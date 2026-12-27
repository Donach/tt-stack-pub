"""Blackhole TP=2 (mesh 1x2) matmul configs, compute configs, and CCL collectives."""
from __future__ import annotations

import math

import ttnn

_TILE_BYTES = {
    ttnn.bfloat16: 2048,
    ttnn.bfloat8_b: 1088,
    ttnn.bfloat4_b: 576,
}

# Verified Blackhole allocatable L1 top is 1,545,984 B (docs/AGMM-WAVE5-ANATOMY.md §2.3).
# Leave ~145 KiB headroom for CB base offset (111,616 B) + runtime scratch.
_DEFAULT_L1_BUDGET = 1_380_000

_PREFILL_PC_CACHE: dict[tuple[int, int, int, int, int, int, int, int, int, int], object] = {}
_DECODE_PC_CACHE: dict[tuple[int, int, int, int, int], object] = {}
_CK_CACHE: dict[tuple[object, object, bool, bool, bool], object] = {}


def str_to_dtype(name: str):
    key = name.strip().lower()
    if key in ("bfp4", "bf4", "bfloat4_b"):
        return ttnn.bfloat4_b
    if key in ("bfp8", "bf8", "bfloat8_b"):
        return ttnn.bfloat8_b
    if key in ("bf16", "bfloat16"):
        return ttnn.bfloat16
    raise ValueError(f"Unsupported TTNN dtype name: {name!r}")


def tp2_compute_config(
    mesh_device,
    weight_dtype,
    *,
    fidelity_override: str = "auto",
    fp32_acc: bool = False,
    packer_l1_acc: bool = True,
    math_approx: bool = False,
):
    if fidelity_override == "lofi":
        fid = ttnn.MathFidelity.LoFi
    elif fidelity_override == "hifi2":
        fid = ttnn.MathFidelity.HiFi2
    elif fidelity_override == "hifi4":
        fid = ttnn.MathFidelity.HiFi4
    else:
        fid = ttnn.MathFidelity.LoFi if weight_dtype == ttnn.bfloat4_b else ttnn.MathFidelity.HiFi2

    arch = mesh_device.arch()
    key = (arch, fid, fp32_acc, packer_l1_acc, math_approx)
    cfg = _CK_CACHE.get(key)
    if cfg is None:
        cfg = ttnn.init_device_compute_kernel_config(
            arch,
            math_fidelity=fid,
            math_approx_mode=math_approx,
            fp32_dest_acc_en=fp32_acc,
            packer_l1_acc=packer_l1_acc,
        )
        _CK_CACHE[key] = cfg
    return cfg


def tp2_sdpa_compute_config(mesh_device, *, lofi: bool = True):
    # AGENTS.md hard rule: NEVER LoFi + fp32_dest_acc_en=True in SDPA (returns uniform constant).
    fid = ttnn.MathFidelity.LoFi if lofi else ttnn.MathFidelity.HiFi2
    return tp2_compute_config(
        mesh_device,
        ttnn.bfloat8_b,
        fidelity_override="lofi" if lofi else "hifi2",
        fp32_acc=False,
        packer_l1_acc=False,
        math_approx=True,
    )


def tp2_decode_1d_config(mesh_device, k_dim: int, n_dim: int, *, in0_block_w: int = 4):
    """110-core 1D multicast config for [1,1,32,K] x [1,1,K,N] decode/verify matmuls."""
    grid = mesh_device.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    key = (gx, gy, int(k_dim), int(n_dim), int(in0_block_w))
    if key in _DECODE_PC_CACHE:
        return _DECODE_PC_CACHE[key]

    if k_dim % 32 or n_dim % 32 or k_dim < 512 or n_dim < 512 or n_dim > 32768:
        _DECODE_PC_CACHE[key] = None
        return None

    kt = k_dim // 32
    nt = n_dim // 32
    bw = int(in0_block_w)
    while bw > 1 and kt % bw != 0:
        bw //= 2
    if kt % bw != 0:
        _DECODE_PC_CACHE[key] = None
        return None

    per_core_n = math.ceil(nt / (gx * gy))
    sub_w = min(4, per_core_n)
    while sub_w > 1 and per_core_n % sub_w != 0:
        sub_w -= 1

    pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(gx, gy),
        in0_block_w=bw,
        out_subblock_h=1,
        out_subblock_w=sub_w,
        per_core_M=1,
        per_core_N=per_core_n,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )
    _DECODE_PC_CACHE[key] = pc
    return pc


def tp2_prefill_2d_config(
    mesh_device,
    m_dim: int,
    k_dim: int,
    n_dim: int,
    weight_dtype,
    *,
    in0_dtype=ttnn.bfloat8_b,
    out_dtype=ttnn.bfloat16,
    max_kblock: int = 16,
    l1_budget: int = _DEFAULT_L1_BUDGET,
):
    """L1-safe 110-core 2D multicast prefill matmul config (transpose_mcast=True).

    Prices actual in0, weight, and output tile bytes so KBLOCK=8..16 fits cleanly
    on Blackhole's 11x10 grid at M=2048 without spilling L1.
    """
    grid = mesh_device.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    in0_tb = _TILE_BYTES.get(in0_dtype, 2048)
    wt_tb = _TILE_BYTES.get(weight_dtype, 2048)
    out_tb = _TILE_BYTES.get(out_dtype, 2048)
    key = (gx, gy, int(m_dim), int(k_dim), int(n_dim), in0_tb, wt_tb, out_tb, int(max_kblock), int(l1_budget))
    if key in _PREFILL_PC_CACHE:
        return _PREFILL_PC_CACHE[key]

    if (
        gx < 8
        or gy < 8
        or m_dim < 128
        or m_dim % 32
        or k_dim % 32
        or n_dim % 32
        or k_dim < 512
        or n_dim < 512
        or n_dim > 32768
    ):
        _PREFILL_PC_CACHE[key] = None
        return None

    mt = m_dim // 32
    kt = k_dim // 32
    nt = n_dim // 32
    pm = math.ceil(mt / gx)
    pn = math.ceil(nt / gy)

    chosen_bw = None
    for cand_bw in (16, 8, 4, 2, 1):
        if cand_bw > max_kblock or kt % cand_bw:
            continue
        # Double-buffered in0 + in1 CBs + output CB (and interm CB when bf16)
        l1_est = 2 * (pm * cand_bw * in0_tb + cand_bw * pn * wt_tb) + pm * pn * out_tb
        if l1_est <= l1_budget:
            chosen_bw = cand_bw
            break

    if chosen_bw is None:
        _PREFILL_PC_CACHE[key] = None
        return None

    best_sub = (1, 1)
    best_area = 1
    for sh in (1, 2, 4):
        if pm % sh:
            continue
        for sw in (1, 2, 3, 4):
            if pn % sw or sh * sw > 8:
                continue
            area = sh * sw
            if area > best_area or (area == best_area and sw > best_sub[1]):
                best_area = area
                best_sub = (sh, sw)

    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(gx, gy),
        in0_block_w=chosen_bw,
        out_subblock_h=best_sub[0],
        out_subblock_w=best_sub[1],
        per_core_M=pm,
        per_core_N=pn,
        transpose_mcast=True,
        fused_activation=None,
    )
    _PREFILL_PC_CACHE[key] = pc
    return pc


def tp2_all_reduce(
    mesh_device,
    tensor,
    *,
    bf8_payload: bool = True,
    keep_bf8: bool = False,
    num_links: int = 2,
    cluster_axis: int = 1,
    memory_config=None,
):
    """TP=2 AllReduce across mesh (1, 2) with optional BF8 payload compression.

    Ports Qwen R-2026-09-29-ab (QWEN36_AR_BF8=1): halves Ethernet wire payload
    from bfloat16 (2048 B/tile) to bfloat8_b (1088 B/tile). When `keep_bf8=True`
    and `tensor` is already `bfloat8_b`, both the pre-AR and post-AR typecasts
    are skipped so downstream `rms_norm(bf8)` consumes it directly.
    """
    src = tensor
    casted = False
    if bf8_payload and tensor.dtype != ttnn.bfloat8_b:
        src = ttnn.typecast(tensor, ttnn.bfloat8_b)
        casted = True

    mc = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
    try:
        reduced = ttnn.all_reduce(
            src,
            cluster_axis=cluster_axis,
            num_links=num_links,
            topology=ttnn.Topology.Linear,
            memory_config=mc,
        )
    except TypeError:
        # Fallback signature for older/sim ttnn builds without cluster_axis/num_links
        reduced = ttnn.all_reduce(src)
    finally:
        if casted:
            src.deallocate(True)

    if (not keep_bf8) and reduced.dtype != ttnn.bfloat16:
        out = ttnn.typecast(reduced, ttnn.bfloat16)
        reduced.deallocate(True)
        return out
    return reduced


def tp2_dram_sharded_config(k_dim: int, n_dim: int, *, m_tiles: int = 1, num_dram_banks: int = 8):
    """Rung 2: DRAM-sharded decode matmul config across Blackhole's 8 GDDR6 banks."""
    k_tiles = k_dim // 32
    n_tiles = n_dim // 32
    per_core_n = math.ceil(n_tiles / num_dram_banks)
    in0_bw = 1
    for cand in (16, 8, 4, 2, 1):
        if k_tiles % cand == 0:
            in0_bw = cand
            break
    return ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
        in0_block_w=in0_bw,
        per_core_M=m_tiles,
        per_core_N=per_core_n,
        fused_activation=None,
    )


def tp2_agmm_linear(
    mesh_device,
    x_sharded,
    weight,
    *,
    compute_kernel_config,
    out_dtype=ttnn.bfloat16,
    cluster_axis: int = 1,
    num_links: int = 2,
    k_block: int = 16,
):
    """Rung 4: Fused AllGather + MinimalMatmul (`all_gather_minimal_matmul_async`) for
    TP=2 prefill when the input is scatter-sharded along K across mesh (1, 2).

    Falls back to `all_gather + tp2_prefill_2d_config` when the experimental op is
    unavailable on the current ttnn build.
    """
    agmm_fn = getattr(ttnn.experimental, "all_gather_minimal_matmul_async", None)
    if agmm_fn is not None:
        m_dim = int(x_sharded.shape[2])
        k_dim = int(weight.shape[-2])
        n_dim = int(weight.shape[-1])
        cfg = ttnn.MinimalMatmulConfig(
            M_block_size=8,
            K_block_size=min(k_block, max(1, (k_dim // 32))),
            N_block_size=8,
            subblock_h=1,
            subblock_w=4,
            compute_with_storage_grid_size=(11, 8),
        )
        return agmm_fn(
            x_sharded,
            weight,
            dim=3,
            cluster_axis=cluster_axis,
            num_links=num_links,
            topology=ttnn.Topology.Linear,
            config=cfg,
            compute_kernel_config=compute_kernel_config,
            dtype=out_dtype,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    # Safe fallback: explicit all_gather + 110-core 2D multicast prefill matmul
    x_full = ttnn.all_gather(x_sharded, dim=3, cluster_axis=cluster_axis, num_links=num_links)
    try:
        pc = tp2_prefill_2d_config(
            mesh_device,
            int(x_full.shape[2]),
            int(weight.shape[-2]),
            int(weight.shape[-1]),
            weight.dtype,
            in0_dtype=x_full.dtype,
            out_dtype=out_dtype,
            max_kblock=k_block,
        )
        return ttnn.linear(
            x_full,
            weight,
            dtype=out_dtype,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            program_config=pc,
            compute_kernel_config=compute_kernel_config,
        )
    finally:
        x_full.deallocate(True)
