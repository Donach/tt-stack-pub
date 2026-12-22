"""Where the connector's worker finds complete handoffs.

  DirSource       recorded wire streams <path>/<handoff id>.pdw (wire.write_stream): recorded fixtures and tests.
  BrokerSource    the box's broker daemon (transport/broker.py) over an abstract unix socket; the arena memfd is
                  mapped and page-locked in this process, so H2D copies are DMA from the bytes the NIC wrote.
  ReceiverSource  a receiver inside this process (TP=1 only: one process must own the TCP port).
"""

from __future__ import annotations

import json
import mmap
import os
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transport"))
import wire  # noqa: E402


class HandoffGone(RuntimeError):
    """The broker dropped or evicted this handoff: it will never complete, so fail the load now."""


class Ready:
    def __init__(self, manifest: dict, getter, keys=None, end: dict | None = None):
        self.manifest = manifest
        self._get = getter
        self.keys = set(keys) if keys is not None else None
        self.end = end

    def frame(self, key: str) -> memoryview:
        return self._get(key)

    def has(self, key: str) -> bool:
        if self.keys is not None:
            return key in self.keys
        try:
            self._get(key)
            return True
        except KeyError:
            return False


class DirSource:
    def __init__(self, path: str):
        self.path = Path(path)
        self._cache: dict[str, Ready] = {}

    def poll(self, hid: str) -> Ready | None:
        r = self._cache.get(hid)
        if r is not None:
            return r
        f = self.path / f"{hid}.pdw"
        if not f.exists():
            return None
        with open(f, "rb") as fh:
            m, frames, end = wire.read_stream_end(fh)
        miss = wire.expected_keys(m, end) - {wire.frame_key(k, h) for k, h, _ in frames}
        if miss:
            raise ValueError(f"{f}: incomplete stream, missing {sorted(miss)[:4]}")
        tab = {wire.frame_key(k, h): memoryview(bytearray(raw)) for k, h, raw in frames}
        r = self._cache[hid] = Ready(m, tab.__getitem__, tab.keys(), end)
        return r

    def release(self, hid: str) -> None:
        self._cache.pop(hid, None)

    def close(self) -> None:
        self._cache.clear()


class ReceiverSource:
    def __init__(self, port: int, arena_mb: int, bind: str = "0.0.0.0", pin: bool = True):
        from receiver import Receiver
        from ring import Arena

        self.rx = Receiver(Arena(arena_mb << 20, pin_cuda=pin), host=bind, port=port)

    def poll(self, hid: str) -> Ready | None:
        h = self.rx.get(hid)
        if h is None or not h.complete.is_set():
            return None
        return Ready(h.manifest, lambda k: self.rx.view(h.frames[k]), h.frames.keys(), h.end)

    def release(self, hid: str) -> None:
        self.rx.release(hid)

    def close(self) -> None:
        self.rx.close()


class BrokerSource:
    """The broker's arena is a memfd it creates at start, so a broker restart leaves this process mapping the old,
    deleted one and its socket dead (2026-11-08: every broker restart needed a pd-rtx-decode restart). Any socket or
    protocol error now reconnects once, maps the new arena and retries the call; the handoffs of the old broker are
    gone with it, so a poll after a reconnect simply sees what the new broker holds."""

    def __init__(self, name: str = "pd-handoff", rank: int = 0, pin: bool = True):
        self.name = name
        self.rank = rank
        self.pin = pin
        self.reconnects = 0
        self._old: list = []  # [mm, buf, pinned] of previous brokers still referenced (closed when possible)
        self.mm = self.buf = None
        self.pinned = False
        self._connect()

    def _connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(30.0)  # connect + hello only; RPCs block as before (a slow broker is not a dead one)
        sock.connect("\0" + self.name)
        msg, fds, _, _ = socket.recv_fds(sock, 4096, 1)
        sock.settimeout(None)
        info = json.loads(msg.split(b"\n")[0])
        self.size = int(info["arena_size"])
        self.mm = mmap.mmap(fds[0], self.size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        os.close(fds[0])
        self.buf = memoryview(self.mm)
        self.pinned = False
        if self.pin:
            from ring import pin_with_cuda

            self.pinned = pin_with_cuda(self.buf)
        self.sock = sock
        self.f = sock.makefile("rwb")

    def _drop_mapping(self) -> None:
        """Unpin and unmap the current arena. Imports still copying from it (non_blocking H2D on the import stream)
        must finish first: synchronize the device, then unregister and unmap. A mapping a live Python view still
        references (mm.close raises BufferError) is kept and retried at the next reconnect."""
        if self.mm is not None:
            if self.pinned:
                try:
                    import torch

                    torch.cuda.synchronize()
                except Exception:  # noqa: BLE001
                    pass
            self._old.append([self.mm, self.buf, self.pinned])
            self.mm = self.buf = None
            self.pinned = False
        keep = []
        for ent in self._old:
            mm, buf, pinned = ent
            try:
                if pinned:
                    import ctypes

                    import torch

                    torch.cuda.cudart().cudaHostUnregister(ctypes.addressof(ctypes.c_char.from_buffer(mm)))
                    ent[2] = False
                buf.release()
                mm.close()
            except Exception:  # noqa: BLE001 - still referenced: keep it until no view does
                keep.append(ent)
        self._old = keep

    def reconnect(self) -> None:
        for c in (getattr(self, "f", None), getattr(self, "sock", None)):
            try:
                if c is not None:
                    c.close()
            except OSError:
                pass
        self._drop_mapping()
        self._connect()
        self.reconnects += 1

    def _rpc(self, obj: dict) -> dict:
        line = json.dumps(obj).encode() + b"\n"
        for attempt in (0, 1):
            try:
                self.f.write(line)
                self.f.flush()
                r = self.f.readline()
                if not r:
                    raise ConnectionError("broker closed the connection")
                return json.loads(r)
            except (OSError, ValueError) as e:
                if attempt:
                    raise
                import logging

                logging.getLogger("vllm.tt_handoff").warning(
                    "TT_HANDOFF_BROKER_RECONNECT rank %d: %r; reconnecting to @%s", self.rank, e, self.name)
                self.reconnect()
        raise AssertionError("unreachable")

    def poll(self, hid: str) -> Ready | None:
        r = self._rpc({"op": "poll", "id": hid})
        if not r.get("ready"):
            if r.get("dropped"):
                raise HandoffGone(f"handoff {hid} was dropped or evicted by the broker")
            return None
        tab = r["frames"]
        buf = self.buf
        return Ready(r["manifest"], lambda k: buf[tab[k][0]: tab[k][0] + tab[k][1]], tab.keys(), r.get("end"))

    def release(self, hid: str) -> None:
        self._rpc({"op": "release", "id": hid, "rank": self.rank})

    def fail(self, hid: str, reason: str, **info) -> None:
        """Tell the broker this rank's load of hid failed (connector report_failures), so the router can move the
        request off the RTX before vLLM re-prefills it locally. Sent before release(). A broker without the op answers
        an error, which is ignored."""
        self._rpc({"op": "fail", "id": hid, "rank": self.rank, "reason": str(reason)[:300], **info})

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def make_source(cfg: dict, tp: int, rank: int):
    kind = cfg.get("kind", "dir")
    if kind == "dir":
        return DirSource(cfg["path"])
    if kind == "broker":
        return BrokerSource(cfg.get("name", "pd-handoff"), rank, pin=cfg.get("pin", True))
    if kind == "receiver":
        if tp != 1:
            raise ValueError("source kind 'receiver' runs the TCP port in-process and needs TP=1; use 'broker'")
        return ReceiverSource(int(cfg.get("port", 18731)), int(cfg.get("arena_mb", 2048)), cfg.get("bind", "0.0.0.0"),
                              cfg.get("pin", True))
    raise ValueError(f"unknown source kind {kind!r}")
