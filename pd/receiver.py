"""Handoff receiver: TCP server for wire format v1 (wire.py), frames land in a preallocated Arena (ring.py).

Per connection: MANIFEST -> reply RESUME with the frame keys already held for that req_id (empty on the first
connection), then data frames, each received straight into the arena and checked against its xxh64, then END -> reply
DONE. A connection that drops mid-frame loses only that frame; the sender reconnects, re-sends the MANIFEST, and
resumes from the RESUME reply. A hash mismatch is answered with ERROR and a close, so the frame is re-sent.

Consumers call ``wait(req_id)`` for a complete ``Handoff`` (manifest + frame table into the arena) and ``release`` it
once the bytes are on the GPU.
"""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass, field

try:
    from . import wire
    from .ring import Arena
except ImportError:  # run as a script / imported by path
    import wire  # type: ignore
    from ring import Arena  # type: ignore

log = logging.getLogger("pd.recv")


@dataclass
class Frame:
    kind: int
    header: dict
    offset: int
    nbytes: int


@dataclass
class Handoff:
    req_id: str
    manifest: dict
    frames: dict[str, Frame] = field(default_factory=dict)
    end: dict | None = None
    complete: threading.Event = field(default_factory=threading.Event)
    t_first: float = 0.0
    t_done: float = 0.0
    bytes_rx: int = 0
    resumes: int = 0
    error: str | None = None
    released: bool = False
    t_touch: float = 0.0  # monotonic: last frame received or last consumer poll (the reaper's clock)
    t_complete: float = 0.0  # monotonic: when it became complete (pressure eviction picks the oldest)
    claimed: bool = False  # a consumer (connector rank) was handed its frame table: never evicted under pressure
    # the router's completion probe saw it complete, so it sent (or is sending) the request to the RTX, whose connector
    # polls only once vLLM schedules it, possibly minutes later from a long waiting queue: never evicted under pressure
    # either; the router drops it at request end if no rank claimed it, else the TTL reaper does
    dispatched: bool = False
    streams: int = 0  # connections currently open for this handoff (a parallel sender opens several)
    max_streams: int = 0
    t_open: float = 0.0  # monotonic: its first MANIFEST arrived
    t_claim: float = 0.0  # monotonic: first claim (a connector rank was handed its frame table); 0 = never

    def missing(self, end: dict | None = None) -> list[str]:
        return sorted(wire.expected_keys(self.manifest, end if end is not None else self.end) - self.frames.keys())


class Receiver:
    RECENT = 32  # finished handoffs kept for inspect()
    MAX_LIST = 64  # inspect() lists at most this many live handoffs / free extents

    def __init__(self, arena: Arena, host: str = "0.0.0.0", port: int = 0, *, verify: bool = True,
                 alloc_timeout: float | None = 600.0, on_complete=None, rcvbuf: int = 8 << 20,
                 ttl_s: float | None = None, end_wait_s: float = 30.0, evict_min_age_s: float | None = None,
                 ttl_held_s: float | None = None):
        if ttl_held_s is not None and ttl_held_s <= 0:
            raise ValueError("ttl_held_s must be > 0")
        self.arena = arena
        # Pressure eviction: when no arena extent fits a frame, free the oldest COMPLETE handoff that no consumer has
        # claimed (polled ready over the broker), no stream is still sending and that has been complete for at least
        # evict_min_age_s, instead of stalling every receive behind it. A claimed handoff may be mid-import (its
        # frames are being copied to the GPU), so it is never evicted; an unclaimed one has no reader. None = off.
        self.evict_min_age_s = evict_min_age_s
        if evict_min_age_s is not None:
            arena.reclaim = self._evict_for
        self.verify = verify
        self.alloc_timeout = alloc_timeout
        self.on_complete = on_complete
        self.rcvbuf = int(float(os.environ["PD_SOCK_BUF_MB"]) * (1 << 20)) if os.environ.get("PD_SOCK_BUF_MB") else rcvbuf
        self.end_wait_s = end_wait_s
        self._lock = threading.Condition()
        self._reqs: dict[str, Handoff] = {}
        self._srv = socket.create_server((host, port), reuse_port=False, backlog=16)
        self.port = self._srv.getsockname()[1]
        self._stop = threading.Event()
        self._conns: set[socket.socket] = set()
        self._t = threading.Thread(target=self._accept_loop, name="pd-recv-accept", daemon=True)
        self._t.start()
        self.stats = {"hash_mismatch": 0, "dropped_partial": 0, "connections": 0, "reaped": 0, "dropped": 0,
                      "evicted": 0, "drop_skipped_claimed": 0}
        # Abandoned handoffs (the router fell back to the RTX, a consumer died) would hold arena space forever; once the
        # arena is full every later handoff stalls for alloc_timeout (traffic-bench re-run 2026-11-01: a 10 GiB arena
        # filled after three incomplete handoffs). drop() frees one on request and refuses it if it arrives later;
        # with ttl_s a reaper frees any handoff untouched (no frame, no poll) for ttl_s.
        self._dropped: dict[str, float] = {}
        self._consumed: dict[str, float] = {}  # claimed by a consumer, then released (imported): bounded LRU
        # Monitoring (inspect()): cumulative counters and the last RECENT finished handoffs. Kept apart from stats so
        # that op=stats keeps its keys. ended: how each handoff left the receiver ("consumed": claimed and released by
        # its consumer; "released": released unclaimed; "dropped", "evicted", "reaped").
        self.totals = {"handoffs_total": 0, "resumes_total": 0, "bytes_in_total": 0, "bytes_out_total": 0,
                       "import_ok": 0, "import_failed": 0,
                       "ended": {"consumed": 0, "released": 0, "dropped": 0, "evicted": 0, "reaped": 0}}
        self._recent: deque = deque(maxlen=self.RECENT)
        self.ttl_s = ttl_s
        # ttl_held_s (broker --ttl-held-s; None = ttl_s, today's behaviour): the reaper's TTL for a handoff a consumer
        # has claimed or the router has dispatched (its request is queued on, or importing into, the RTX). A request
        # waiting in vLLM's queue is not polled by its connector until it is scheduled, so with one TTL for all, the
        # reaper freed the export of a request still queued (2026-11-16: 15 complete dispatched handoffs reaped after
        # 300 s, each then re-prefilled locally on the RTX: HandoffGone -> kv_load_failure_policy recompute). Must be
        # > 0 (a crashed router's dispatched handoffs must still be freed some day; checked on entry, before binding).
        self.ttl_held_s = ttl_held_s
        # Loads a consumer reported failed (op "fail", connector report_failures): hid -> {"reason", ...}. The router's
        # watch (op "status") sees it and moves the request off the RTX before its local re-prefill (--rescue-lost-
        # handoff). Bounded like _dropped.
        self._failed: dict[str, dict] = {}
        if ttl_s:
            threading.Thread(target=self._reap_loop, name="pd-recv-reaper", daemon=True).start()

    # ---------------------------------------------------------------------------------------------------------
    def _accept_loop(self):
        self._srv.settimeout(0.5)
        while not self._stop.is_set():
            try:
                s, addr = self._srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            if self.rcvbuf > 0:  # 0 = kernel autotuning (tcp_rmem max), see PD_SOCK_BUF_MB
                s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self.rcvbuf)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self._lock:
                self._conns.add(s)
                self.stats["connections"] += 1
            threading.Thread(target=self._serve, args=(s, addr), name=f"pd-recv-{addr}", daemon=True).start()

    def _serve(self, s: socket.socket, addr):
        h: Handoff | None = None
        try:
            while True:
                fh = wire.recv_frame_header(s)
                if fh is None:
                    return
                kind, n = fh
                if kind == wire.MANIFEST:
                    m = wire.recv_json(s, n, kind)
                    if h is not None:
                        with self._lock:
                            h.streams -= 1
                    h = self._open(m)
                    with self._lock:
                        h.streams += 1
                        h.max_streams = max(h.max_streams, h.streams)
                    s.sendall(wire.encode_json_frame(wire.RESUME, {"req_id": h.req_id, "have": sorted(h.frames)}))
                elif kind in wire.DATA_KINDS:
                    if h is None:
                        raise wire.WireError("data frame before MANIFEST")
                    if not self._recv_data(s, h, kind, n):
                        s.sendall(wire.encode_json_frame(wire.ERROR, {"error": "xxh64 mismatch"}))
                        return
                elif kind == wire.END:
                    if h is None:
                        raise wire.WireError("END before MANIFEST")
                    end = wire.recv_json(s, n, kind)
                    missing = self._finish_wait(h, end)
                    s.sendall(wire.encode_json_frame(wire.DONE, {"req_id": h.req_id, "ok": not missing,
                                                                 "missing": missing}))
                elif kind == wire.ERROR:
                    err = wire.recv_json(s, n, kind)
                    if h is not None:
                        with self._lock:
                            h.error = str(err.get("error"))
                            self._lock.notify_all()
                    return
                else:
                    raise wire.WireError(f"unexpected frame kind {kind}")
        except (ConnectionError, OSError, wire.WireError, ValueError) as e:
            if not self._stop.is_set():
                log.info("connection %s for %s ended: %s", addr, h.req_id if h else "?", e)
        finally:
            with self._lock:
                self._conns.discard(s)
                if h is not None:
                    h.streams -= 1
                    self._lock.notify_all()
            try:
                s.close()
            except OSError:
                pass

    def _open(self, m: dict) -> Handoff:
        if m.get("v") != 1 or m.get("layout_version", 1) != 1:
            raise wire.WireError(f"unsupported manifest version {m.get('v')}/{m.get('layout_version')}")
        rid = str(m["req_id"])
        with self._lock:
            if rid in self._dropped:
                raise wire.WireError(f"{rid}: dropped by its consumer (fell back); not accepted")
            self._consumed.pop(rid, None)  # sent again: no longer "imported already"
            h = self._reqs.get(rid)
            if h is None or h.released:
                now = time.monotonic()
                h = Handoff(rid, m, t_first=time.perf_counter(), t_touch=now, t_open=now)
                self._reqs[rid] = h
                self.totals["handoffs_total"] += 1
            else:
                if h.manifest.get("token_ids") != m.get("token_ids") or h.manifest.get("n_tokens") != m.get(
                        "n_tokens"):
                    raise wire.WireError(f"{rid}: resumed MANIFEST differs from the first one")
                if not m.get("stream"):  # stream > 0: a parallel sender's extra connection, not a resume
                    h.resumes += 1
                    self.totals["resumes_total"] += 1
            return h

    def _recv_data(self, s: socket.socket, h: Handoff, kind: int, n: int) -> bool:
        hdr, lead, hdr_len = wire.recv_data_header(s, n)
        key = wire.frame_key(kind, hdr)
        raw_size = n - hdr_len
        t_alloc = time.monotonic()
        off = self.arena.alloc(raw_size, self.alloc_timeout)
        waited = time.monotonic() - t_alloc
        if waited > 0.5:  # the arena was full: this connection (and the sender behind it) stalled
            self.stats["alloc_wait_s"] = self.stats.get("alloc_wait_s", 0.0) + waited
            a = self.arena
            ext = a.extents() if hasattr(a, "extents") else -1
            big = a.largest_free() if hasattr(a, "largest_free") else -1
            log.warning("%s: arena full, alloc of %d B waited %.1f s (after the wait: arena used %d B, %d free extents, "
                        "largest %d B, %d live handoffs)", h.req_id, raw_size, waited, a.used(), ext, big,
                        len(self._reqs))
        ok = False
        try:
            mv = self.arena.view(off, raw_size)
            mv[: len(lead)] = lead
            wire.recv_exact_into(s, mv[len(lead):])
            if self.verify and wire.xxh64_hex(mv) != hdr.get("xxh64"):
                self.stats["hash_mismatch"] += 1
                log.warning("%s %s: xxh64 mismatch", h.req_id, key)
                return False
            ok = True
        finally:
            if not ok:
                self.arena.free(off)
                if not self._stop.is_set():
                    self.stats["dropped_partial"] += 1
        with self._lock:
            old = h.frames.get(key)
            h.frames[key] = Frame(kind, hdr, off, raw_size)
            h.bytes_rx += raw_size
            self.totals["bytes_in_total"] += raw_size
            h.t_touch = time.monotonic()
            self._lock.notify_all()  # _finish_wait: END may have arrived on another stream
            if h.released:  # dropped or reaped while this frame was in flight
                h.frames.pop(key, None)
                old, off_free = None, off
            else:
                off_free = None
        if off_free is not None:
            self.arena.free(off_free)
            raise wire.WireError(f"{h.req_id}: dropped/reaped while receiving; connection closed")
        if old is not None:
            self.arena.free(old.offset)
        return True

    def _finish_wait(self, h: Handoff, end: dict) -> list[str]:
        """END of a parallel send arrives on one stream while the others may still be draining their sockets: wait
        (up to end_wait_s) for the missing frames while another stream of this handoff is open."""
        deadline = time.monotonic() + self.end_wait_s
        with self._lock:
            while h.missing(end) and h.streams > 1 and not self._stop.is_set():
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self._lock.wait(min(left, 0.5))
        return self._finish(h, end)

    def _finish(self, h: Handoff, end: dict) -> list[str]:
        missing = h.missing(end)
        if not missing:
            with self._lock:
                h.end = end
                h.t_done = time.perf_counter()
                h.t_complete = time.monotonic()
                h.complete.set()
                self._lock.notify_all()
            if self.on_complete is not None:
                self.on_complete(h)
        return missing

    # ---------------------------------------------------------------------------------------------------------
    def get(self, req_id: str, touch: bool = False) -> Handoff | None:
        with self._lock:
            h = self._reqs.get(req_id)
            if h is not None and touch:
                h.t_touch = time.monotonic()
            return h

    def gone(self, req_id: str) -> bool:
        """req_id was dropped or evicted (and not re-sent): a consumer polling it will never see it complete."""
        with self._lock:
            return req_id in self._dropped and req_id not in self._reqs

    def poll(self, req_id: str, claim: bool = False, dispatch: bool = False) -> dict | None:
        """Touch req_id; None unless it is complete, else its manifest, END and frame table (offset, nbytes). claim:
        the caller will read the frames (a connector rank), so pressure eviction must leave it alone from now on.
        dispatch: the router's completion probe; a complete handoff it sees is about to be routed to the RTX, which
        polls it only when vLLM schedules the request, so it is not evictable from then on either."""
        with self._lock:
            h = self._reqs.get(req_id)
            if h is None:
                return None
            h.t_touch = time.monotonic()
            if not h.complete.is_set():
                return None
            if claim:
                if not h.claimed:
                    h.t_claim = h.t_touch
                h.claimed = True
            if dispatch:
                h.dispatched = True
            return {"manifest": h.manifest, "end": h.end,
                    "frames": {k: [fr.offset, fr.nbytes] for k, fr in h.frames.items()}}

    def drop(self, req_id: str, unclaimed_only: bool = False) -> bool:
        """The consumer gave up on req_id: free it now and refuse it if its producer sends it (again) later.
        unclaimed_only: the router's end-of-request cleanup; a handoff a connector rank already claimed is left to that
        connector's release (it may still be importing), and returns True without dropping."""
        return self.drop_ex(req_id, unclaimed_only) != "absent"

    def drop_ex(self, req_id: str, unclaimed_only: bool = False) -> str:
        """drop() that says what happened: "dropped", "absent" (not held; still refused if sent later) or "skipped"
        (unclaimed_only and a rank claimed it: left alone)."""
        with self._lock:
            h = self._reqs.get(req_id)
            if unclaimed_only and h is not None and h.claimed:
                self.stats["drop_skipped_claimed"] += 1
                return "skipped"
            self._dropped[req_id] = time.monotonic()
            while len(self._dropped) > 4096:
                self._dropped.pop(next(iter(self._dropped)))
            had = h is not None
            if had:
                self.stats["dropped"] += 1
        self._release(req_id, "dropped")
        return "dropped" if had else "absent"

    def _evict_for(self, n: int) -> bool:
        """Arena reclaim hook: free the oldest evictable handoff (see evict_min_age_s). True if one was freed."""
        now = time.monotonic()
        with self._lock:
            cand = [h for h in self._reqs.values() if h.complete.is_set() and not h.claimed and not h.dispatched
                    and not h.released
                    and h.streams <= 0 and now - h.t_complete >= self.evict_min_age_s]
            if not cand:
                return False
            h = min(cand, key=lambda x: x.t_complete)
            self._reqs.pop(h.req_id, None)
            h.released = True
            frames = list(h.frames.values())
            h.frames.clear()
            self._dropped[h.req_id] = now
            self.stats["evicted"] += 1
            self._ended_locked(h, "evicted", now)
        log.warning("evicting handoff %s for a %d B frame: complete and unclaimed for %.0f s (%d bytes)", h.req_id, n,
                    now - h.t_complete, h.bytes_rx)
        for f in frames:
            self.arena.free(f.offset)
        return True

    def _reap_loop(self):
        while not self._stop.wait(min(5.0, self.ttl_s / 4)):
            now = time.monotonic()
            with self._lock:
                old = [rid for rid, h in self._reqs.items() if now - h.t_touch > self._ttl_of(h)]
            for rid in old:
                h = self._reqs.get(rid)
                log.warning("reaping handoff %s: untouched for %.0f s (%s, %d bytes)", rid, now - h.t_touch if h else -1,
                            "complete" if h and h.complete.is_set() else "incomplete", h.bytes_rx if h else 0)
                self.stats["reaped"] += 1
                # complete: a connector still polling it (RTX queue > TTL) is told "dropped", not left to time out.
                # Incomplete: not marked, its sender may still resume it (a stalled sender is untouched while blocked)
                if h is not None and h.complete.is_set():
                    with self._lock:
                        self._dropped[rid] = now
                        while len(self._dropped) > 4096:
                            self._dropped.pop(next(iter(self._dropped)))
                try:
                    self._release(rid, "reaped")
                except Exception:  # noqa: BLE001 - a dead reaper fills the arena; log and keep reaping
                    self.stats["reap_errors"] = self.stats.get("reap_errors", 0) + 1
                    log.exception("reaping %s failed", rid)

    def _ttl_of(self, h: Handoff) -> float:
        """The reaper's TTL for h: ttl_held_s for a claimed or dispatched handoff (when set), else ttl_s."""
        if self.ttl_held_s is not None and (h.claimed or h.dispatched):
            return self.ttl_held_s
        return self.ttl_s

    def mark_failed(self, req_id: str, info: dict) -> None:
        """A consumer's load of req_id failed (its engine will re-prefill the request locally unless the router moves
        it): remember why, first report wins, for status() / poll replies."""
        with self._lock:
            if req_id not in self._failed:
                self._failed[req_id] = dict(info, t=round(time.time(), 3))
                self.stats["load_failed"] = self.stats.get("load_failed", 0) + 1
                while len(self._failed) > 4096:
                    self._failed.pop(next(iter(self._failed)))

    def failed(self, req_id: str) -> dict | None:
        with self._lock:
            return self._failed.get(req_id)

    def status(self, req_id: str, touch: bool = False) -> dict:
        """Read-only state of req_id, never the frame table (op "status", the router's watch of a request it sent to
        the RTX). state: "writing" | "ready" | "claimed" | "consumed" | "gone" (dropped/evicted/reaped, will never
        complete) | "absent". touch (the router's keepalive): refresh the reaper clock and mark a complete handoff
        dispatched, exactly as the router's completion probe does."""
        with self._lock:
            h = self._reqs.get(req_id)
            if h is not None:
                if touch:
                    h.t_touch = time.monotonic()
                    if h.complete.is_set():
                        h.dispatched = True
                state = "claimed" if h.claimed else "ready" if h.complete.is_set() else "writing"
            elif req_id in self._consumed:
                state = "consumed"
            elif req_id in self._dropped:
                state = "gone"
            else:
                state = "absent"
            out = {"state": state}
            f = self._failed.get(req_id)
            if f is not None:
                out["failed"] = f
            return out

    def wait(self, req_id: str, timeout: float | None = None) -> Handoff | None:
        """The complete handoff, or None on timeout."""
        with self._lock:
            ok = self._lock.wait_for(lambda: (h := self._reqs.get(req_id)) is not None and h.complete.is_set(),
                                     timeout)
            return self._reqs[req_id] if ok else None

    def view(self, f: Frame) -> memoryview:
        return self.arena.view(f.offset, f.nbytes)

    def release(self, req_id: str) -> None:
        """The consumer is done with req_id (its bytes are on the GPU): free it."""
        self._release(req_id, None)

    def _release(self, req_id: str, reason: str | None) -> None:
        """reason None: the consumer's release ("consumed" if it claimed it, else "released"); else why it went."""
        with self._lock:
            h = self._reqs.pop(req_id, None)
            if h is None:
                return
            h.released = True
            now = time.monotonic()
            if reason is None:
                reason = "failed" if req_id in self._failed else "consumed" if h.claimed else "released"
            if reason == "consumed":  # a dropped/reaped claimed handoff was not imported: not "consumed"
                self._consumed[req_id] = now
                while len(self._consumed) > 4096:
                    self._consumed.pop(next(iter(self._consumed)))
            self._ended_locked(h, reason, now)
            frames = list(h.frames.values())
            h.frames.clear()
        for f in frames:
            self.arena.free(f.offset)

    def _ended_locked(self, h: Handoff, reason: str, now: float) -> None:
        """Count how h left and keep its latencies for inspect(). Caller holds _lock; O(1)."""
        t = self.totals
        t["ended"][reason] = t["ended"].get(reason, 0) + 1
        if reason == "consumed":
            t["import_ok"] += 1
            t["bytes_out_total"] += sum(f.nbytes for f in h.frames.values())  # held frames: a re-sent one once
        elif h.claimed:
            t["import_failed"] += 1
        done = h.complete.is_set()
        self._recent.append((h.req_id, reason, h.bytes_rx, h.manifest.get("n_tokens"), h.manifest.get("prefix_tokens"),
                             h.t_done - h.t_first if done else None,
                             h.t_claim - h.t_complete if done and h.t_claim else None,
                             now - h.t_claim if h.t_claim else None, now - h.t_open, now))

    def inspect(self, max_handoffs: int = MAX_LIST, max_extents: int = MAX_LIST, max_recent: int = RECENT) -> dict:
        """Read-only monitoring snapshot: live handoffs (oldest first, at most MAX_LIST), cumulative counters, the
        last RECENT finished handoffs and the arena's free-extent map. Copies plain values under _lock (O(live)),
        formats outside it; the arena is read under its own lock afterwards (never both held)."""
        max_handoffs = max(0, min(int(max_handoffs), self.MAX_LIST))
        max_extents = max(0, min(int(max_extents), self.MAX_LIST))
        max_recent = max(0, min(int(max_recent), self.RECENT))
        with self._lock:
            now = time.monotonic()
            live = len(self._reqs)
            rows = []
            for h in self._reqs.values():
                if len(rows) >= max_handoffs:
                    break
                fr = next(iter(h.frames.values()), None) if h.frames else None
                rows.append((h.req_id, h.complete.is_set(), h.claimed, h.dispatched, h.manifest.get("n_tokens"),
                             h.manifest.get("prefix_tokens"), h.bytes_rx, len(h.frames),
                             fr.offset if fr is not None else None, h.t_open, h.t_complete, h.t_claim, h.t_first,
                             h.t_done, h.streams, h.resumes))
            totals = dict(self.totals, ended=dict(self.totals["ended"]))
            recent = list(self._recent)[len(self._recent) - max_recent:] if max_recent else []
        wall = time.time() - now  # monotonic -> epoch seconds

        def ep(t):
            return round(wall + t, 3) if t else None

        def r6(x):
            return None if x is None else round(x, 6)

        hs = []
        for (rid, done, claimed, disp, ntok, ptok, nb, nfr, off, t_open, t_cpl, t_claim, t_first, t_done, streams,
             resumes) in rows:
            state = "importing" if claimed else "ready" if done else "writing"
            hs.append({"id": rid, "state": state, "dispatched": disp, "n_tokens": ntok, "prefix_tokens": ptok,
                       "bytes": nb, "frames": nfr, "arena_off": off, "age_s": r6(now - t_open),
                       "t_open": ep(t_open), "t_ready": ep(t_cpl) if done else None,
                       "t_claim": ep(t_claim) if claimed else None,
                       "export_s": r6(t_done - t_first) if done else None,
                       # ready: waiting for the consumer so far; importing: how long it waited before the claim
                       "wait_s": r6((t_claim or now) - t_cpl) if done else None,
                       "import_s": r6(now - t_claim) if claimed else None,
                       "streams": streams, "resumes": resumes})
        rec = [{"id": rid, "end": why, "bytes": nb, "n_tokens": ntok, "prefix_tokens": ptok, "export_s": r6(ex),
                "wait_s": r6(wt), "import_s": r6(im), "total_s": r6(tot), "t_end": ep(t_end)}
               for rid, why, nb, ntok, ptok, ex, wt, im, tot, t_end in recent]
        return {"live": live, "handoffs": hs, "truncated": live > len(hs), "totals": totals, "recent": rec,
                "arena": self.arena.snapshot(max_extents)}

    def consumed(self, req_id: str) -> bool:
        """req_id was claimed by a consumer and released (it imported it), and was not sent again since."""
        with self._lock:
            return req_id in self._consumed and req_id not in self._reqs

    def close(self) -> None:
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass
        with self._lock:
            conns = list(self._conns)
        for c in conns:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self.arena.close()
