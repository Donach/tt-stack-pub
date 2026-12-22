"""The routing rule, shared by the live router and the trace replay (docs/pd-handoff.md)."""

from __future__ import annotations

TT_BLOCK = 2048


def tt_prefix(held: int) -> int:
    """The prefix TT may skip exporting: what the RTX holds, floored to TT's 2048-token block (the TT producer refuses others)."""
    return (held // TT_BLOCK) * TT_BLOCK


EXPORT_PREFIX_MODES = ("held", "session", "full", "delta")


def export_prefix(held: int, mode: str = "held", source: str | None = "session") -> int:
    """prefix_tokens of a TT export: the span TT may skip because the RTX should already hold it (docs/pd-handoff.md).

    "held" (today): tt_prefix(held). The connector imports only if the RTX's GPU-local prefix hit at its first query is
      at least this; otherwise the CPU tier loads what it has and the RTX prefills the rest, and the TT prefill and wire
      are wasted (t4: 87 of 126 handoffs, handoff_audit.py).
    "session": tt_prefix(held) only when the hold is the session's own previous prompt; a family head shared with
      other sessions ("other") ships from 0 (the RTX keeps no GDN checkpoint at a head boundary: every "other" hold in
      t4 was refused with "GPU holds 0").
    "full": always 0. The connector then imports [GPU-local hit, n) whatever the RTX holds, so a handoff is never
      refused; costs the wire for the whole prompt (80k tokens: 2.1 GB, ~0.8 s at 2.7 GB/s) and the broker arena.
    """
    if mode == "held" or (mode == "session" and source == "session"):
        return tt_prefix(held)
    if mode in ("session", "full", "delta"):
        return 0  # delta: the router computes its prefix with delta_prefix() (needs the GPU-resident LCP and n)
    raise ValueError(f"unknown export-prefix mode {mode!r}")


def delta_prefix(gpu_lcp: int, n: int, margin: int = 832) -> int:
    """--export-prefix delta: prefix_tokens of a TT export when the RTX GPU pool probably still holds the attention KV
    of the prompt's first gpu_lcp tokens (any session: own turns and shared family heads alike).

    The RTX connector takes the full-attention prefix hit even where vLLM keeps no GDN checkpoint (vLLM 0.32 divergent
    hybrid hit; TT ships the GDN state at n anyway), so the attention blocks are all it needs. ``margin`` backs off
    one RTX block: vLLM caches only full blocks and drops the last block of the MTP (eagle) group. Floored to TT's
    2048 block and kept below n. 0 = ship the full prompt. If the RTX evicted part of it after all, the connector asks
    TT for the missing span itself (a fill export), so a wrong guess costs a TT round trip, not an RTX re-prefill."""
    p = min(gpu_lcp - margin, n - 1)
    return max(0, (p // TT_BLOCK) * TT_BLOCK)


def local_delta(n: int, held: int, source: str | None, max_delta: int) -> bool:
    """--rtx-local-delta: the RTX prefills the new suffix itself (no TT, no wire) when the hold is the session's own
    previous prompt and the suffix is at most max_delta tokens (0 = off). The RTX finds the prefix in its GPU cache
    or its CPU tier (OffloadingConnector); it prefills the delta instead of the 833-1,664-token ckpt tail."""
    return max_delta > 0 and source == "session" and held > 0 and 0 <= n - held <= max_delta


RTX_CKPT_BLOCK = 832  # vLLM's hybrid attention/mamba block on the RTX (align mode), docs/pd-handoff.md


def rtx_checkpoint(n: int, block: int = RTX_CKPT_BLOCK) -> int:
    """The position at which vLLM (align mode) keeps the GDN-state checkpoint of an n-token prompt, i.e. the longest
    prefix a later turn can hit: one block below the last block boundary under n-1. Measured on decode host
    (bench/runs/pd-r3-20261101/prefix-after-handoff.jsonl): n=32001 -> 30784, n=25001 -> 24128, native and imported."""
    return max(0, ((n - 1) // block - 1) * block)


def handoff_n(n: int, mode: str = "n1", min_tail: int = 0, ckpt_block: int = RTX_CKPT_BLOCK) -> int:
    """Tokens TT prefills for an n-token prompt. "n1": n-1 (the N-1 rule, docs/pd-handoff.md). "boundary":
    the last TT block boundary at or below n-1-min_tail, so the RTX prefills the remaining min_tail+1 .. min_tail+2048
    tokens itself (round 2: min_tail = the MTP window, so the drafter's whole window is RTX-computed).
    "ckpt" (default since pd-r3): at most the RTX's checkpoint position rtx_checkpoint(n), so the GDN state vLLM keeps
    for the session's next turn is one the RTX holds (imported at that position, or computed itself). With "n1" the
    import ends past the checkpoint, vLLM keeps no state, and every follow-up turn of a handed-off session misses the
    RTX prefix cache (traffic-bench re-run 2026-11-01: 0 of 32,129 reusable tokens hit). The RTX prefills 833-1,664
    tokens (more with min_tail)."""
    if mode == "n1":
        return n - 1
    if mode == "ckpt":
        return max(0, min(rtx_checkpoint(n, ckpt_block), n - 1 - min_tail))
    if mode == "boundary":
        return max(0, ((n - 1 - min_tail) // TT_BLOCK) * TT_BLOCK)
    raise ValueError(f"unknown handoff mode {mode!r}")


def decide(n: int, held: int, threshold: int, tt_enabled: bool, client_kv: bool = False) -> tuple[str, str]:
    """(route, reason) for a prompt of n tokens of which the RTX holds the first `held`."""
    if client_kv:
        return "rtx", "client-kv_transfer_params"
    if n - held < threshold:
        return "rtx", "below-threshold"
    if not tt_enabled:
        return "rtx", "tt-handoff-off"
    if n - 1 - tt_prefix(held) <= 0:
        return "rtx", "nothing-to-export"
    return "tt", "above-threshold"
