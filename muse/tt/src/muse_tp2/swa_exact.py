"""Host-side SWA-2048 mask geometry and leak-accounting helpers.

Pure Python (no torch, no ttnn) so the host unit tests and the Blackhole
hardware probe share one exact definition of:

  - the true token-level causal SWA window: ``[gpos - window + 1, gpos]``;
  - the legacy ``sparse_sdpa_msa(block_size=128)`` block selection, whose
    left edge is ``b_lo = max(0, (gpos - window + 1) // block_size)`` and
    which selects whole blocks with no token-level left-window mask;
  - the exact ``scaled_dot_product_attention(is_causal=True,
    sliding_window_size=window)`` path over a concatenated ``[prev, cur]``
    KV span, where query row ``prev_len + r`` sees concatenated keys
    ``[prev_len + r - window + 1, prev_len + r]`` (identical to the global
    SWA window whenever ``prev_len == window``).
"""
from __future__ import annotations

import math

SWA_WINDOW = 2048
SWA_BLOCK_SIZE = 128


def swa_window_bounds(gpos: int, window: int = SWA_WINDOW) -> tuple[int, int]:
    """Inclusive ``(lo, hi)`` key global positions attended by query ``gpos``."""
    gpos = int(gpos)
    window = int(window)
    if window <= 0:
        raise ValueError(f"window must be > 0, got {window}")
    return max(0, gpos - window + 1), gpos


def swa_token_allowed(qpos: int, kpos: int, window: int = SWA_WINDOW) -> bool:
    """True iff token ``kpos`` lies in the exact causal SWA window of ``qpos``."""
    lo, hi = swa_window_bounds(qpos, window)
    return lo <= int(kpos) <= hi


def sliding_sdpa_allowed(qpos_concat: int, kpos_concat: int, window: int = SWA_WINDOW) -> bool:
    """TTNN ``scaled_dot_product_attention(is_causal=True, sliding_window_size=window)``
    mask predicate over a padded/concat Q==K sequence."""
    lo, hi = swa_window_bounds(qpos_concat, window)
    return lo <= int(kpos_concat) <= hi


def msa_block_range(
    gpos: int,
    window: int = SWA_WINDOW,
    block_size: int = SWA_BLOCK_SIZE,
) -> tuple[int, int]:
    """Legacy ``get_swa_msa_indices`` selected block range ``(b_lo, b_cur)`` inclusive."""
    gpos = int(gpos)
    window = int(window)
    block_size = int(block_size)
    if window <= 0 or block_size <= 0:
        raise ValueError("window and block_size must be > 0")
    b_cur = gpos // block_size
    b_lo = max(0, (gpos - window + 1) // block_size)
    return b_lo, b_cur


def msa128_build_indices_rows(
    rows: int,
    *,
    prev_len: int,
    window: int = SWA_WINDOW,
    block_size: int = SWA_BLOCK_SIZE,
) -> tuple[list[list[int]], int]:
    """Host equivalent of ``MuseTP2KVCache.get_swa_msa_indices``.

    Returns ``(rows_out, topk)`` where each row is the selected block-id list
    padded with ``-1`` sentinels to ``topk`` (64B DRAM aligned).
    """
    rows = int(rows)
    prev_len = int(prev_len)
    window = int(window)
    block_size = int(block_size)
    max_blks = math.ceil(window / block_size) + 1
    topk = ((max_blks + 15) // 16) * 16
    out: list[list[int]] = []
    for r in range(rows):
        gpos = prev_len + r
        b_lo, b_cur = msa_block_range(gpos, window, block_size)
        row = list(range(b_lo, b_cur + 1))
        if len(row) > topk:
            raise ValueError(f"selected {len(row)} blocks exceeds topk={topk} at row={r}")
        row.extend([-1] * (topk - len(row)))
        out.append(row)
    return out, topk


def msa_token_allowed(
    qpos: int,
    kpos: int,
    *,
    window: int = SWA_WINDOW,
    block_size: int = SWA_BLOCK_SIZE,
    causal: bool = True,
) -> bool:
    """Token-level semantic of ``sparse_sdpa_msa(..., chunk_start_idx=prev_len)``.

    ``sparse_sdpa_msa`` enforces causality at token granularity inside the
    selected blocks (via ``chunk_start_idx``) but has NO left-window token
    mask: every token of every selected block ``b_lo..b_cur`` passes.
    """
    qpos = int(qpos)
    kpos = int(kpos)
    if kpos < 0:
        return False
    if causal and kpos > qpos:
        return False
    b_lo, b_cur = msa_block_range(qpos, window, block_size)
    b = kpos // int(block_size)
    return b_lo <= b <= b_cur


def msa_expired_leak_count(
    gpos: int,
    *,
    window: int = SWA_WINDOW,
    block_size: int = SWA_BLOCK_SIZE,
) -> int:
    """How many expired tokens (< ``gpos - window + 1``) the legacy block
    selection exposes for query ``gpos`` when no token-level left mask applies."""
    lo, _ = swa_window_bounds(gpos, window)
    b_lo, _ = msa_block_range(gpos, window, block_size)
    block_start = b_lo * int(block_size)
    return max(0, lo - block_start)


def sliding_sdpa_concat_matches_exact(
    rows: int,
    *,
    prev_len: int = SWA_WINDOW,
    window: int = SWA_WINDOW,
) -> bool:
    """Check the concat-Q geometry used by the exact path for all query rows.

    The path concatenates ``[prev_len, rows]`` keys and pads Q with a discarded
    ``prev_len`` prefix so real query row ``r`` sits at concat position
    ``prev_len + r``. For the global layout ``prev_len == window`` (the served
    two-chunk case), TTNN's causal sliding mask at concat position
    ``prev_len + r`` must equal the exact SWA window of global query position
    ``prev_len + r`` for every concatenated key.
    """
    if int(prev_len) != int(window):
        return False
    total_k = int(prev_len) + int(rows)
    for r in range(int(rows)):
        gpos = int(prev_len) + r
        for kpos in range(total_k):
            if sliding_sdpa_allowed(gpos, kpos, window) != swa_token_allowed(gpos, kpos, window):
                return False
    return True
