"""Device-side multi-chunk SWA-2048 attention paths for Muse Glimmer TP=2.

Two modes are exposed through ``MUSE_TP2_SWA_EXACT_MODE``:

``msa128`` (default, legacy)
    Multi-chunk SWA uses ``ttnn.transformer.sparse_sdpa_msa(block_size=128)``
    with block IDs from ``MuseTP2KVCache.get_swa_msa_indices``. Selecting whole
    128-token blocks with only a causal token mask leaks up to 127 expired
    tokens on the left window edge (``b_lo = max(0, (gpos - window + 1)//128)``).

``chunked_sdpa`` (exact)
    Uses the native ``ttnn.transformer.scaled_dot_product_attention`` with
    ``is_causal=True`` and ``sliding_window_size=2048``. TTNN's regular SDPA
    requires ``Sq == Sk`` when ``is_causal=True`` and its chunked paged variant
    hardcodes ``sliding_window_size = std::nullopt`` in this tt-metal tree
    (``sdpa.cpp``), so we run over a contiguous ``[k_prev, k_cur]`` span of
    length ``L = prev_len + rows`` with Q padded by a discarded ``prev_len``
    prefix: real Q row ``r`` sits at concat index ``prev_len + r`` and the
    native causal sliding mask is exactly ``[prev_len+r-window+1, prev_len+r]``
    = the exact global SWA window when ``prev_len == window``. No
    ROW_MAJOR/TILE layout conversions are needed.

    Exact C++ hook if a zero-dummy-row candidate is wanted later: add
    ``std::optional<uint32_t> sliding_window_size`` to the two
    ``chunked_scaled_dot_product_attention`` overloads in
    ``ttnn/cpp/ttnn/operations/transformer/sdpa/sdpa.cpp`` (replace the
    ``std::nullopt // sliding_window_size (not supported yet)`` arguments),
    thread it through ``sdpa.hpp`` + ``sdpa_nanobind.cpp``, and pass it to
    ``ttnn::prim::sdpa``. The device kernels in ``sdpa/device/kernels`` already
    accept ``is_chunked && sliding_window_size > 0`` (reader and streaming
    compute both add the chunk offset to ``q_start_tile``/``q_low_idx`` and
    narrow the K loop with ``SlidingWindowLoopGeometry``; the mask generator
    handles ``is_chunked`` + sliding). That would read the 66-page SWA ring
    directly with no dummy Q rows and no concat.
"""
from __future__ import annotations


def build_sliding_sdpa_program_config(mesh_device, total_len: int, *, q_chunk_size: int | None = None,
                                      k_chunk_size: int | None = None, exp_approx_mode: bool = True):
    """Build an ``SDPAProgramConfig`` for the exact sliding-window path."""
    import ttnn

    total_len = int(total_len)
    if q_chunk_size is None:
        q_chunk_size = 256 if total_len % 256 == 0 else 128
    if k_chunk_size is None:
        k_chunk_size = q_chunk_size
    return ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=mesh_device.compute_with_storage_grid_size(),
        q_chunk_size=int(q_chunk_size),
        k_chunk_size=int(k_chunk_size),
        exp_approx_mode=bool(exp_approx_mode),
    )


def _repeat_q_prefix(q, prev_len: int):
    """Return ``(prefix, owned)`` where ``prefix`` has ``prev_len`` sequence rows.

    ``prefix`` is a slice/repetition of ``q`` used only as a discarded dummy
    prefix; it never mutates or aliases ownership of ``q``.
    """
    import ttnn

    rows = int(q.shape[2])
    nqh = int(q.shape[1])
    head_dim = int(q.shape[3])
    prev_len = int(prev_len)
    if prev_len <= 0:
        return None, False
    if prev_len == rows:
        return q, False
    if prev_len < rows:
        return ttnn.slice(q, [0, 0, 0, 0], [1, nqh, prev_len, head_dim]), True
    cur = q
    owned = False
    cur_len = rows
    while cur_len < prev_len:
        nxt = ttnn.concat([cur, cur], dim=2)
        if owned:
            cur.deallocate(True)
        cur = nxt
        owned = True
        cur_len *= 2
    if cur_len > prev_len:
        sl = ttnn.slice(cur, [0, 0, 0, 0], [1, nqh, prev_len, head_dim])
        if owned:
            cur.deallocate(True)
        cur = sl
        owned = True
    return cur, owned


def _build_q_with_prefix(q, prev_len: int):
    """Return ``q_full`` of length ``prev_len + rows`` with real Q at ``[prev_len:]``."""
    import ttnn

    rows = int(q.shape[2])
    prev_len = int(prev_len)
    if prev_len <= 0:
        return q, False
    if prev_len == rows:
        # One concat: [q, q], real rows are the trailing copy.
        return ttnn.concat([q, q], dim=2), True
    prefix, owned = _repeat_q_prefix(q, prev_len)
    q_full = ttnn.concat([prefix, q], dim=2)
    if owned:
        prefix.deallocate(True)
    return q_full, True


def msa128_attention(
    q,
    k_prev,
    v_prev,
    k_cur,
    v_cur,
    idx_tt,
    *,
    scale: float,
    prev_len: int,
    block_size: int = 128,
    compute_kernel_config,
):
    """Legacy multi-chunk SWA via ``sparse_sdpa_msa`` (block granularity, leaky left edge)."""
    import ttnn

    k_cat = ttnn.concat([k_prev, k_cur], dim=2)
    v_cat = ttnn.concat([v_prev, v_cur], dim=2)
    q_rm = ttnn.to_layout(q, ttnn.ROW_MAJOR_LAYOUT)
    attn_out = None
    try:
        attn_out = ttnn.transformer.sparse_sdpa_msa(
            q_rm,
            k_cat,
            v_cat,
            idx_tt,
            scale=float(scale),
            block_size=int(block_size),
            chunk_start_idx=int(prev_len),
            compute_kernel_config=compute_kernel_config,
        )
        if attn_out.layout != ttnn.TILE_LAYOUT:
            attn_tile = ttnn.to_layout(attn_out, ttnn.TILE_LAYOUT)
            attn_out.deallocate(True)
            attn_out = attn_tile
        return attn_out
    finally:
        q_rm.deallocate(True)
        k_cat.deallocate(True)
        v_cat.deallocate(True)


def sliding_sdpa_attention(
    q,
    k_prev,
    v_prev,
    k_cur,
    v_cur,
    *,
    prev_len: int,
    window: int,
    scale: float,
    program_config=None,
    compute_kernel_config=None,
):
    """Exact multi-chunk SWA via native causal ``scaled_dot_product_attention``.

    ``q`` is TILE ``[1, nqh, rows, d]``; ``k_prev/v_prev`` are TILE
    ``[1, nkv, prev_len, d]`` and ``k_cur/v_cur`` are TILE ``[1, nkv, rows, d]``
    (bf16 or bfloat8_b). Returns TILE ``[1, nqh, rows, d]``.

    The call computes a full ``L = prev_len + rows`` causal sliding-window SDPA
    and slices the real current rows. Requires ``Sq == Sk`` (satisfied by the
    padded Q concat), ``is_causal=True`` and native
    ``sliding_window_size`` -- never the hanging ``Sq != Sk + is_causal=False +
    attn_mask`` combination from AGENTS.md.
    """
    import ttnn

    rows = int(q.shape[2])
    nqh = int(q.shape[1])
    head_dim = int(q.shape[3])
    prev_len = int(prev_len)
    k_cat = ttnn.concat([k_prev, k_cur], dim=2)
    v_cat = ttnn.concat([v_prev, v_cur], dim=2)
    q_full, q_owned = _build_q_with_prefix(q, prev_len)
    attn_full = None
    try:
        attn_full = ttnn.transformer.scaled_dot_product_attention(
            q_full,
            k_cat,
            v_cat,
            is_causal=True,
            scale=float(scale),
            sliding_window_size=int(window),
            program_config=program_config,
            compute_kernel_config=compute_kernel_config,
        )
        attn_out = ttnn.slice(
            attn_full,
            [0, 0, prev_len, 0],
            [1, nqh, prev_len + rows, head_dim],
        )
        if attn_out.layout != ttnn.TILE_LAYOUT:
            attn_tile = ttnn.to_layout(attn_out, ttnn.TILE_LAYOUT)
            attn_out.deallocate(True)
            attn_out = attn_tile
        return attn_out
    finally:
        if q_owned:
            q_full.deallocate(True)
        k_cat.deallocate(True)
        v_cat.deallocate(True)
        if attn_full is not None:
            attn_full.deallocate(True)
