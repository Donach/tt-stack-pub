"""Prefix tracker: how many leading tokens of a prompt the RTX engine (or the TT engine) probably still holds.

This is the fallback estimate used before the first vLLM KV event arrives or when the router is started
without ``--kv-events-endpoint``. With KV events wired (``pd/kv_events.py``), the delta export uses the
real RTX attention prefix-cache chain instead. The tracker mirrors what the router itself sent there:

  * one entry per session: the token ids of the last prompt the router sent to that engine for the session;
  * entries are kept in LRU order, and only the most recent ones whose lengths sum to ``capacity_tokens`` (the
    engine's KV pool) count as held: older ones are assumed evicted;
  * held(prompt) = the longest common prefix with any held entry (the session's own one first; other sessions'
    entries cover a shared system prompt), floored to ``block``. On the RTX hybrid (mamba cache mode align, 832-token
    attention block, --max-num-batched-tokens 4096) a prefix hit lands only where a GDN state was checkpointed, i.e. at
    a scheduled chunk end, not at every 832 block: a 4,401-token prompt re-sent with 877 tokens appended hit 3,328
    tokens = 4 x 832, the largest 832 multiple <= 4096 (bench/runs/pd-router-live-20261031T202013Z.jsonl, n=1). So the
    router floors to 3328 multiples, which matches full 3328-token chunks from token 0. Measured once, on an idle
    engine: when other requests share the 4096-token step budget, chunk ends (and so the checkpoints) move to other 832
    multiples, and the estimate can be off by up to one chunk either way. TT hits at 2048. With
    ``--enable-prompt-tokens-details`` on the RTX server, usage.prompt_tokens_details.cached_tokens would give the real
    hit per request (the router logs usage as is).

It is an estimate. Over-estimating costs nothing in correctness: a TT handoff whose ``prefix_tokens`` exceeds what the
RTX actually holds is refused by the connector, which then prefills locally (tt_handoff_connector.py).
"""

from __future__ import annotations

import threading
from array import array
from collections import OrderedDict


def _pack(tokens) -> bytes:
    return array("I", tokens).tobytes()


def lcp_bytes(a: bytes, b: bytes) -> int:
    """Longest common prefix in 4-byte tokens, by binary search over memcmp'd slices (C speed)."""
    lo, hi = 0, min(len(a), len(b)) // 4
    if a[: hi * 4] == b[: hi * 4]:
        return hi
    while lo < hi:  # invariant: a[:lo] == b[:lo], a[:hi] != b[:hi]
        mid = (lo + hi + 1) // 2
        if a[: mid * 4] == b[: mid * 4]:
            lo = mid
        else:
            hi = mid - 1
    return lo


class PrefixTracker:
    def __init__(self, capacity_tokens: int = 340_938, block: int = 832, max_entries: int = 256):
        self.capacity = int(capacity_tokens)
        self.block = max(1, int(block))
        self.max_entries = max_entries
        self._e: OrderedDict[str, bytes] = OrderedDict()  # session -> packed tokens, oldest first
        self._lock = threading.Lock()

    def _resident(self, capacity: int | None = None):
        """(session, packed) pairs still inside the capacity budget (default self.capacity), most recent first."""
        cap = self.capacity if capacity is None else capacity
        used = 0
        for sid in reversed(self._e):
            t = self._e[sid]
            n = len(t) // 4
            if used + n > cap and used > 0:
                return
            used += n
            yield sid, t

    def held(self, session: str | None, tokens, capacity: int | None = None) -> dict:
        """{"held": floored tokens, "lcp": raw tokens, "source": "session"|"other"|None}. capacity overrides the
        budget for this lookup (the delta export asks what the RTX GPU pool alone still holds)."""
        q = _pack(tokens)
        best, src = 0, None
        with self._lock:
            for sid, t in self._resident(capacity):
                n = lcp_bytes(q, t)
                if n > best or (n == best and n and sid == session):
                    best, src = n, ("session" if sid == session else "other")
        return {"held": (best // self.block) * self.block, "lcp": best, "source": src}

    def update(self, session: str | None, tokens) -> None:
        if session is None:
            return
        with self._lock:
            self._e.pop(session, None)
            self._e[session] = _pack(tokens)
            while len(self._e) > self.max_entries:
                self._e.popitem(last=False)

    def drop_older(self, session: str) -> int:
        """The RTX evicted `session`'s prefix: its LRU evicts oldest first, so every entry older than that session's
        is gone too. Drop them; returns how many."""
        with self._lock:
            if session not in self._e:
                return 0
            n = 0
            while next(iter(self._e)) != session:
                self._e.popitem(last=False)
                n += 1
            return n

    def forget(self, session: str) -> None:
        with self._lock:
            self._e.pop(session, None)

    def stats(self) -> dict:
        with self._lock:
            res = list(self._resident())
            return {"sessions": len(self._e), "resident_sessions": len(res),
                    "resident_tokens": sum(len(t) // 4 for _, t in res), "capacity": self.capacity,
                    "block": self.block}
