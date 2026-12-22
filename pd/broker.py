"""Handoff broker: one TCP receiver for the box, shared with every vLLM worker process (TP ranks).

The receive arena is an anonymous memfd. Workers connect to an abstract unix socket (no filesystem path, so nothing
in /dev/shm and nothing logind's RemoveIPC can delete), receive the memfd once (SCM_RIGHTS), map it, page-lock it for
CUDA, and then ask over the same socket, per handoff id, whether it is complete and where its frames are. A handoff's
arena space is freed once every rank (``--ranks``) has released it.

  python broker.py --port 18731 --arena-mb 4096 --ranks 4 --name pd-handoff

Protocol (JSON lines, worker -> broker): {"op":"poll","id":h} -> {"ready":false} | {"ready":true,"manifest":{...},
"frames":{key:[offset,nbytes]}} (a ready reply claims the handoff: never evicted under arena pressure; the router's
completion probe sends "probe":true and does not claim); {"op":"release","id":h,"rank":r} -> {"ok":true};
{"op":"drop","id":h[,"unclaimed_only":true]} -> {"ok":true,"had":bool}; {"op":"stats"} -> counters;
{"op":"status","id":h[,"touch":true]} -> {"state": writing|ready|claimed|consumed|gone|absent[, "failed": {...}]}
(never the frame table; touch = the router's keepalive of a request queued on the RTX, see Receiver.status);
{"op":"fail","id":h,"rank":r,"reason":...} -> {"ok":true} (a connector's load of h failed; Receiver.mark_failed);
{"op":"inspect"} -> read-only monitoring snapshot (live handoffs, totals, recent latencies, free extents; see
Receiver.inspect). The first message from the broker on
a new connection is {"arena_size":N} with the memfd attached.
"""

from __future__ import annotations

import argparse
import json
import logging
import socket
import threading
import time

try:
    from .receiver import Receiver
    from .ring import Arena
except ImportError:
    from receiver import Receiver  # type: ignore
    from ring import Arena  # type: ignore

log = logging.getLogger("pd.broker")


class Broker:
    def __init__(self, receiver: Receiver, name: str = "pd-handoff", ranks: int = 1):
        self.rx = receiver
        self.ranks = ranks
        self.name = name
        self._released: dict[str, set[int]] = {}
        self._lock = threading.Lock()
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.srv.bind("\0" + name)
        self.srv.listen(64)
        self._stop = threading.Event()
        threading.Thread(target=self._accept, daemon=True, name="pd-broker").start()

    def _accept(self):
        while not self._stop.is_set():
            try:
                c, _ = self.srv.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(c,), daemon=True).start()

    def _serve(self, c: socket.socket):
        try:
            socket.send_fds(c, [json.dumps({"arena_size": self.rx.arena.size}).encode() + b"\n"], [self.rx.arena.fd])
            f = c.makefile("rwb")
            for line in f:
                req = json.loads(line)
                op, hid = req.get("op"), str(req.get("id"))
                if op == "poll":
                    # A poll that returns the frame table claims the handoff (no pressure eviction from then on),
                    # unless it is the router's completion probe ("probe": true), which never reads the frames.
                    # The probe also marks it dispatched: the router routes it to the RTX now, and the RTX's
                    # connector may poll only much later (vLLM waiting queue), so it is not evictable either.
                    probe = bool(req.get("probe"))
                    r = self.rx.poll(hid, claim=not probe, dispatch=probe)
                    if r is not None:
                        out = dict(r, ready=True)
                    else:  # dropped/evicted: say so, so a connector fails the load now instead of at load_timeout_s
                        out = {"ready": False, "dropped": True} if self.rx.gone(hid) else {"ready": False}
                        if self.rx.consumed(hid):  # imported and released already (a fill's grace probe asks)
                            out["consumed"] = True
                        elif not out.get("dropped"):
                            out["state"] = self.rx.status(hid)["state"]  # absent | writing
                elif op == "status":
                    out = self.rx.status(hid, touch=bool(req.get("touch")))
                elif op == "fail":
                    info = {k: req[k] for k in ("rank", "reason", "t_lo", "n_tokens", "prefix_tokens") if k in req}
                    if isinstance(info.get("reason"), str):
                        info["reason"] = info["reason"][:300]
                    self.rx.mark_failed(hid, info)
                    log.warning("load of handoff %s failed on the RTX: %s", hid, json.dumps(info))
                    out = {"ok": True}
                elif op == "release":
                    with self._lock:
                        s = self._released.setdefault(hid, set())
                        s.add(int(req.get("rank", 0)))
                        done = len(s) >= self.ranks
                        if done:
                            del self._released[hid]
                    if done:
                        self.rx.release(hid)
                    out = {"ok": True}
                elif op == "drop":
                    res = self.rx.drop_ex(hid, unclaimed_only=bool(req.get("unclaimed_only")))
                    if res != "skipped":  # a skipped (claimed) handoff keeps the ranks' releases counted so far
                        with self._lock:
                            self._released.pop(hid, None)
                    out = {"ok": True, "had": res != "absent", "result": res}
                elif op == "stats":
                    a = self.rx.arena
                    out = {"stats": dict(self.rx.stats), "handoffs": len(self.rx._reqs),
                           "arena_used": a.used(), "arena_size": a.size, "arena_extents": a.extents(),
                           "arena_largest_free": a.largest_free()}
                elif op == "inspect":
                    out = self.inspect(req)
                else:
                    out = {"error": f"unknown op {op}"}
                f.write(json.dumps(out).encode() + b"\n")
                f.flush()
        except (OSError, ValueError) as e:
            log.info("broker client ended: %s", e)
        finally:
            c.close()

    def inspect(self, req: dict | None = None) -> dict:
        """op=inspect (read-only, for dashboards polling at ~10 Hz): Receiver.inspect() plus, per listed handoff, how
        many of the ranks released it so far. Optional caps max_handoffs / max_extents / max_recent (never above the
        receiver's)."""
        req = req or {}
        t0 = time.perf_counter()
        kw = {k: req[k] for k in ("max_handoffs", "max_extents", "max_recent") if type(req.get(k)) is int}
        out = self.rx.inspect(**kw)
        with self._lock:
            rel = {h["id"]: len(self._released[h["id"]]) for h in out["handoffs"] if h["id"] in self._released}
        for h in out["handoffs"]:
            h["ranks_released"] = rel.get(h["id"], 0)
        out["ranks"] = self.ranks
        out["v"] = 1
        out["t"] = round(time.time(), 3)
        out["inspect_us"] = round((time.perf_counter() - t0) * 1e6, 1)
        return out

    def close(self):
        self._stop.set()
        self.srv.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18731)
    ap.add_argument("--arena-mb", type=int, default=4096)
    ap.add_argument("--ranks", type=int, default=1)
    ap.add_argument("--name", default="pd-handoff")
    ap.add_argument("--ttl-s", type=float, default=300.0,
                    help="free a handoff untouched (no frame received, no consumer poll) for this long; 0 = never")
    ap.add_argument("--ttl-held-s", type=float, default=None,
                    help="reaper TTL for a handoff a consumer claimed or the router dispatched (its request is queued "
                         "on the RTX); default = --ttl-s (unchanged). Must be > 0: a router crash would otherwise "
                         "leave its dispatched handoffs in the arena forever (deploy: 1800)")
    ap.add_argument("--evict-min-age-s", type=float, default=60.0,
                    help="when no arena extent fits a frame, evict the oldest complete handoff no consumer has claimed "
                         "that has been complete this long, instead of blocking; <0 = never evict")
    a = ap.parse_args()
    if a.ttl_held_s is not None and a.ttl_held_s <= 0:
        ap.error("--ttl-held-s must be > 0")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(name)s:%(message)s")
    rx = Receiver(Arena(a.arena_mb << 20), host=a.bind, port=a.port, ttl_s=a.ttl_s or None,
                  evict_min_age_s=a.evict_min_age_s if a.evict_min_age_s >= 0 else None, ttl_held_s=a.ttl_held_s)
    Broker(rx, a.name, a.ranks)
    log.info("PD_BROKER engaged: tcp %s:%d, arena %d MiB (free-list), abstract unix @%s, %d ranks, ttl %s s, "
             "evict-min-age %s s%s", a.bind, rx.port, a.arena_mb, a.name, a.ranks, a.ttl_s, a.evict_min_age_s,
             "" if a.ttl_held_s is None else f", ttl-held {a.ttl_held_s} s")
    threading.Event().wait()


if __name__ == "__main__":
    main()
