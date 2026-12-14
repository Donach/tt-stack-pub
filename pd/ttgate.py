"""TT admission gate for pd-router: at most `limit` TT prefill requests in flight, the rest wait in the router in
priority order (PD-SPLIT-DESIGN §8.15).

vLLM-TT serves its queue first come first served and S12P prefills one prompt per step, so the order in which
prefills reach TT is the order they run in. Holding them in the router lets the router choose that order:
  * "fifo": arrival order (with limit > 0 this only bounds TT's queue);
  * "sjf": fewest tokens to export first (the TT work is ~0.83 s + tokens / TT rate, pdsim), with aging so a long
    prefill waits at most `max_wait_s` behind shorter ones.

limit = 0 disables the gate (today's behaviour: every TT request is sent at once).
"""

from __future__ import annotations

import asyncio
import contextlib
import heapq
import itertools
import time


class TTGate:
    def __init__(self, limit: int = 0, policy: str = "fifo", max_wait_s: float = 60.0):
        if policy not in ("fifo", "sjf"):
            raise ValueError(f"unknown TT queue policy {policy!r}")
        self.limit, self.policy, self.max_wait_s = int(limit), policy, float(max_wait_s)
        self.inflight = 0
        self._heap: list = []  # (key, seq, t_enq, future)
        self._size: dict[int, int] = {}  # id(waiter or running token) -> export tokens, for backlog_tokens
        self._seq = itertools.count()

    @property
    def queued(self) -> int:
        return sum(1 for *_, f in self._heap if not f.done())

    @property
    def backlog_tokens(self) -> int:
        """Export tokens running on TT or queued for it (running ones counted in full: an upper bound)."""
        return sum(self._size.values()) if self.limit > 0 else 0

    def _key(self, size: int, t_enq: float, seq: int):
        if self.policy == "fifo":
            return (0, seq)
        return (0, size, seq)

    def _release_next(self) -> None:
        now = time.monotonic()
        # aging: a request that has waited max_wait_s goes ahead of everything (in arrival order)
        if self.policy == "sjf" and self._heap:
            aged = [e for e in self._heap if not e[3].done() and now - e[2] >= self.max_wait_s]
            if aged:
                e = min(aged, key=lambda e: e[1])
                self._heap.remove(e)
                heapq.heapify(self._heap)
                self.inflight += 1
                e[3].set_result(None)
                return
        while self._heap:
            _, _, _, fut = heapq.heappop(self._heap)
            if not fut.done():  # a cancelled waiter's future is done
                self.inflight += 1
                fut.set_result(None)
                return

    @contextlib.asynccontextmanager
    async def slot(self, size: int = 0):
        """async with gate.slot(export_tokens): ... ; yields the seconds spent queued."""
        t0 = time.monotonic()
        if self.limit <= 0:
            yield 0.0
            return
        tok = object()
        self._size[id(tok)] = int(size)
        try:
            async with self._slot(size, t0) as waited:
                yield waited
        finally:
            self._size.pop(id(tok), None)

    @contextlib.asynccontextmanager
    async def _slot(self, size: int, t0: float):
        if self.inflight < self.limit and not self.queued:
            self.inflight += 1
        else:
            fut = asyncio.get_running_loop().create_future()
            seq = next(self._seq)
            heapq.heappush(self._heap, (self._key(size, t0, seq), seq, t0, fut))
            try:
                await fut
            except asyncio.CancelledError:
                if fut.done() and not fut.cancelled():  # granted just as we were cancelled: pass the slot on
                    self.inflight -= 1
                    self._release_next()
                raise
        try:
            yield time.monotonic() - t0
        finally:
            self.inflight -= 1
            if self.inflight < self.limit:
                self._release_next()
