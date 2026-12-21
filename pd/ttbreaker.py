"""TT circuit breaker for pd-router (--tt-breaker; incident 2026-11-13: TT prod down 38 min for a card window, every
request still tried TT first and the adaptive chooser picked tt-direct on stale TT metrics).

States:
  closed     TT is healthy: normal routing.
  open       TT is down: no request is sent to TT (export, tt-direct, tt-resubmit, overflow/sticky tt-serve); they go
             straight to the RTX. Entered at once on a hard failure (connect refused / connect timeout, HTTP 502/503/504)
             or after `fail_open` consecutive soft failures (other 5xx, a connection dropped mid-request).
  half-open  a probe (or any TT answer) succeeded after an open: traffic still avoids TT until `close_after` consecutive
             successes; any failure re-opens. This is where a flapping TT stays.

Hold (planned maintenance, POST /router/tt-hold): `hold()` opens the breaker and keeps it open, whatever TT answers,
until `release()` or the hold's TTL runs out. TT's unit places it before a deploy restart so no new request is sent to
a TT that is about to stop; once the hold ends, the usual probes close the breaker (and --tt-drain moves RTX requests
back). The TTL bounds a hold whose release never comes.

Signals come from every HTTP exchange with the TT backend (BreakerTransport observes the router's httpx client, so
exports, fills, tt-serve / tt-direct requests, /metrics polls and the active /health probe all count). Read and pool
timeouts are not failures (a busy TT is not a down TT). Any answer below 500 is a success (TT is up).
"""

from __future__ import annotations

import logging
import time
from typing import Callable

import httpx

log = logging.getLogger("pd.router")

CLOSED, OPEN, HALF = "closed", "open", "half-open"
HARD_STATUS = (502, 503, 504)


class TTBreaker:
    def __init__(self, close_after: int = 3, fail_open: int = 2, clock: Callable[[], float] = time.monotonic,
                 on_change: Callable[[str, str, str], None] | None = None):
        self.close_after, self.fail_open = max(1, int(close_after)), max(1, int(fail_open))
        self.clock = clock
        self.on_change = on_change
        self.state = CLOSED
        self.since = clock()
        self.oks = 0  # consecutive successes (half-open)
        self.fails = 0  # consecutive soft failures
        self.opens = 0
        self.transitions: dict[str, int] = {}
        self.last_reason = ""
        self.last_change_ts: str | None = None
        self.held_until: float | None = None
        self.hold_reason = ""
        self.holds = 0

    @property
    def allow(self) -> bool:
        """True when requests may go to TT (closed)."""
        return self.state == CLOSED

    @property
    def held(self) -> bool:
        """A maintenance hold is in force (placed and neither released nor expired)."""
        return self.held_until is not None and self.clock() < self.held_until

    def hold(self, reason: str, ttl_s: float) -> None:
        """Open now and stay open until release() or ttl_s from now; a second hold replaces the first's TTL."""
        self.held_until = self.clock() + max(0.0, float(ttl_s))
        self.hold_reason = reason[:200]
        self.holds += 1
        self.oks = self.fails = 0
        log.info("PD_ROUTER tt-breaker hold for %.0f s (%s)", ttl_s, self.hold_reason)
        self._go(OPEN, f"hold: {reason}")

    def release(self) -> None:
        """End the hold. The breaker stays open; probes close it as after any outage."""
        if self.held_until is not None:
            log.info("PD_ROUTER tt-breaker hold released (%s)", self.hold_reason)
        self.held_until = None

    def _go(self, new: str, reason: str) -> None:
        old = self.state
        if new == old:
            return
        self.state, self.since, self.last_reason = new, self.clock(), reason[:200]
        self.last_change_ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        key = f"{old}->{new}"
        self.transitions[key] = self.transitions.get(key, 0) + 1
        if new == OPEN:
            self.opens += 1
        log.info("PD_ROUTER tt-breaker %s -> %s (%s) opens=%d", old, new, self.last_reason, self.opens)
        if self.on_change is not None:
            self.on_change(old, new, reason)

    def failure(self, reason: str, hard: bool = True) -> None:
        self.oks = 0
        if self.state != CLOSED:  # open stays open; half-open re-opens on any failure
            self._go(OPEN, reason)
            return
        self.fails = 0 if hard else self.fails + 1
        if hard or self.fails >= self.fail_open:
            self.fails = 0
            self._go(OPEN, reason)

    def success(self, reason: str = "ok") -> None:
        self.fails = 0
        if self.held:  # TT still answers while it drains; that is no reason to send it work
            return
        if self.state == OPEN:
            self.oks = 1
            self._go(HALF, reason)
        elif self.state == HALF:
            self.oks += 1
        if self.state == HALF and self.oks >= self.close_after:
            self.oks = 0
            self._go(CLOSED, f"{self.close_after} consecutive ok ({reason})")

    def observe(self, exc: BaseException | None = None, status: int | None = None, what: str = "") -> None:
        """Classify one TT exchange: an exception raised by the transport, or the response status."""
        if exc is not None:
            if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
                self.failure(f"{what}{type(exc).__name__}: {exc}", hard=True)
            elif isinstance(exc, (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError)):
                self.failure(f"{what}{type(exc).__name__}: {exc}", hard=False)
            # ReadTimeout / WriteTimeout / PoolTimeout / anything else: no liveness signal
            return
        if status is None:
            return
        if status >= 500:
            self.failure(f"{what}HTTP {status}", hard=status in HARD_STATUS)
        else:
            self.success(f"{what}HTTP {status}")

    def snapshot(self) -> dict:
        snap = {"state": self.state, "since_s": round(self.clock() - self.since, 2), "opens": self.opens}
        if self.held:
            snap["held_s"] = round(self.held_until - self.clock(), 2)
        return snap

    def stats(self) -> dict:
        return {**self.snapshot(), "transitions": dict(self.transitions), "last_reason": self.last_reason,
                "last_change": self.last_change_ts, "close_after": self.close_after, "fail_open": self.fail_open,
                "holds": self.holds, "hold_reason": self.hold_reason}


class BreakerTransport(httpx.AsyncBaseTransport):
    """Wraps the router's httpx transport; every exchange with the TT backend (scheme, host, port of tt_url) feeds the
    breaker. Exceptions are re-raised unchanged and responses returned unchanged."""

    def __init__(self, inner: httpx.AsyncBaseTransport, tt_url: str, breaker: TTBreaker):
        self.inner, self.breaker = inner, breaker
        u = httpx.URL(tt_url)
        self.key = (u.scheme, u.host, u.port)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if (request.url.scheme, request.url.host, request.url.port) != self.key:
            return await self.inner.handle_async_request(request)
        what = f"{request.method} {request.url.path}: "
        try:
            resp = await self.inner.handle_async_request(request)
        except Exception as e:  # noqa: BLE001 - classified, then re-raised as is
            self.breaker.observe(exc=e, what=what)
            raise
        self.breaker.observe(status=resp.status_code, what=what)
        return resp

    async def aclose(self) -> None:
        await self.inner.aclose()
