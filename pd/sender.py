"""Handoff sender for wire format v1 (wire.py) with resume after a dropped connection.

``send_handoff(addr, manifest, frames)`` streams data frames as the producer yields them (TT exports one block per
finished 2048-token chunk, so ``frames`` is normally a generator that blocks on the prefill). Every frame is kept by
reference until the receiver's DONE, so after a drop the sender reconnects, re-sends the MANIFEST, reads the RESUME
reply (the keys the receiver already holds) and re-sends only what is missing, then continues with the generator.
"""

from __future__ import annotations

import logging
import os
import queue
import socket
import threading
import time
from dataclasses import dataclass, field

try:
    from . import wire
except ImportError:
    import wire  # type: ignore

log = logging.getLogger("pd.send")


@dataclass
class SendStats:
    frames: int = 0
    bytes_payload: int = 0
    bytes_wire: int = 0
    reconnects: int = 0
    resent_frames: int = 0
    skipped_on_resume: int = 0
    t_start: float = 0.0
    t_end: float = 0.0
    errors: list = field(default_factory=list)

    @property
    def seconds(self) -> float:
        return self.t_end - self.t_start


class FaultInjector:
    """Test hook: drop the connection after ``after_frames`` data frames, ``mid_frame`` bytes into the next one."""

    def __init__(self, after_frames: int, mid_frame: int = 1000, times: int = 1):
        self.after, self.mid, self.times = after_frames, mid_frame, times
        self.count = 0

    def maybe_kill(self, sock: socket.socket, parts: list) -> bool:
        if self.times <= 0 or self.count < self.after:
            self.count += 1
            return False
        self.times -= 1
        self.count = 0
        head = b"".join(bytes(p) for p in parts)[: self.mid] if self.mid else b""
        if head:
            sock.sendall(head)
        sock.shutdown(socket.SHUT_RDWR)
        sock.close()
        raise ConnectionResetError("injected fault")


class Sender:
    def __init__(self, host: str, port: int, *, connect_timeout: float = 10.0, max_retries: int = 20,
                 backoff: float = 0.2, sndbuf: int | None = None, fault: FaultInjector | None = None,
                 done_timeout: float = 120.0, streams: int | None = None):
        self.addr = (host, port)
        self.connect_timeout = connect_timeout
        self.max_retries = max_retries
        self.backoff = backoff
        # 40 GbE readiness: PD_SOCK_BUF_MB (default 8; the kernel caps it at net.core.wmem_max / rmem_max) and
        # PD_STREAMS parallel TCP connections per handoff (default 1 = the v1 single stream).
        self.sndbuf = sndbuf if sndbuf is not None else int(float(os.environ.get("PD_SOCK_BUF_MB", "8")) * (1 << 20))
        self.streams = max(1, streams if streams is not None else int(os.environ.get("PD_STREAMS", "1")))
        self.fault = fault
        self.done_timeout = done_timeout

    def _connect(self) -> socket.socket:
        s = socket.create_connection(self.addr, timeout=self.connect_timeout)
        s.settimeout(None)
        if self.sndbuf > 0:  # 0 = leave kernel autotuning on (tcp_wmem max); an explicit size caps at wmem_max
            s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, self.sndbuf)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return s

    @staticmethod
    def _read_reply(s: socket.socket, want: int, timeout: float | None) -> dict:
        s.settimeout(timeout)
        try:
            fh = wire.recv_frame_header(s)
            if fh is None:
                raise ConnectionError("receiver closed before replying")
            kind, n = fh
            obj = wire.recv_json(s, n, kind)
        finally:
            s.settimeout(None)
        if kind == wire.ERROR:
            raise ConnectionError(f"receiver ERROR: {obj}")
        if kind != want:
            raise wire.WireError(f"expected {wire.KIND_NAMES[want]}, got {wire.KIND_NAMES.get(kind, kind)}")
        return obj

    def _handshake(self, manifest: dict) -> tuple[socket.socket, set[str]]:
        s = self._connect()
        s.sendall(wire.encode_json_frame(wire.MANIFEST, manifest))
        r = self._read_reply(s, wire.RESUME, self.connect_timeout)
        return s, set(r.get("have", ()))

    def send_handoff(self, manifest: dict, frames) -> SendStats:
        """Send one request. ``frames``: iterable of (kind, header dict, raw buffer). Returns stats; raises after
        ``max_retries`` failed reconnects."""
        st = SendStats(t_start=time.perf_counter())
        sent: dict[str, list] = {}  # key -> parts (kept until DONE)
        kv_frames = 0
        kv_blocks: set[int] = set()
        it = iter(frames)
        exhausted = False
        attempts = 0
        s = None
        have: set[str] = set()
        if self.streams > 1 and self.fault is None:
            try:
                s, have, exhausted, kv_frames = self._parallel(manifest, it, sent, kv_blocks, st)
            except (ConnectionError, OSError, TimeoutError, wire.WireError) as e:
                # fall back to the single-stream resume path: it re-handshakes, re-sends what the receiver lacks and
                # continues the producer where the parallel phase stopped
                st.errors.append(f"parallel: {e!r}")
                kv_frames = sum(1 for k in sent if k.startswith("kv"))
                s, attempts = None, 1
        while True:
            try:
                if s is None:
                    s, have = self._handshake(manifest)
                    if attempts or st.frames:
                        st.reconnects += 1
                        todo = [k for k in sent if k not in have]
                        st.skipped_on_resume += len(sent) - len(todo)
                        for k in todo:
                            self._send_parts(s, sent[k])
                            st.resent_frames += 1
                            st.bytes_wire += sum(memoryview(p).nbytes for p in sent[k])
                while not exhausted:
                    try:
                        kind, h, raw = next(it)
                    except StopIteration:
                        exhausted = True
                        break
                    parts = wire.data_frame_parts(kind, h, raw)
                    key = wire.frame_key(kind, h)
                    sent[key] = parts
                    st.frames += 1
                    if kind == wire.KV_BLOCK:
                        kv_frames += 1
                        kv_blocks.add(int(h["block"]))
                    st.bytes_payload += memoryview(raw).nbytes
                    if key in have:  # the receiver already holds it (resumed request, producer replayed)
                        st.skipped_on_resume += 1
                        continue
                    if self.fault is not None:
                        self.fault.maybe_kill(s, parts)
                    self._send_parts(s, parts)
                    st.bytes_wire += sum(memoryview(p).nbytes for p in parts)
                s.sendall(wire.encode_json_frame(wire.END, {"blocks": len(kv_blocks), "kv_frames": kv_frames,
                                                                 "frames": st.frames, "ok": True}))
                done = self._read_reply(s, wire.DONE, self.done_timeout)
                if done.get("ok"):
                    s.close()
                    st.t_end = time.perf_counter()
                    return st
                # The receiver lacks frames we believe were sent: resend those we hold; a missing key we never had
                # means the producer did not yield it, which is fatal.
                miss = done.get("missing", [])
                unknown = [k for k in miss if k not in sent]
                if unknown:
                    s.sendall(wire.encode_json_frame(wire.ERROR, {"error": f"producer lacks {unknown[:8]}"}))
                    raise wire.WireError(f"receiver wants frames the producer never yielded: {unknown[:8]}")
                for k in miss:
                    self._send_parts(s, sent[k])
                    st.resent_frames += 1
                s.close()
                s = None  # reconnect: the resume path re-checks completeness and sends END again
            except (ConnectionError, OSError, TimeoutError) as e:
                st.errors.append(repr(e))
                attempts += 1
                if s is not None:
                    try:
                        s.close()
                    except OSError:
                        pass
                    s = None
                if attempts > self.max_retries:
                    raise
                log.info("connection lost (%s), resume attempt %d", e, attempts)
                time.sleep(min(self.backoff * attempts, 2.0))

    def _parallel(self, manifest: dict, it, sent: dict, kv_blocks: set, st: SendStats):
        """Spread the producer's frames over ``streams`` connections (round robin, a bounded queue each). Returns the
        primary socket (END/DONE go over it), the keys the receiver held at the handshake, whether the producer is
        exhausted, and the KV frame count. Raises on any stream failure (the caller resumes single-stream)."""
        socks, have = [], set()
        try:
            for i in range(self.streams):
                s = self._connect()
                s.sendall(wire.encode_json_frame(wire.MANIFEST, dict(manifest, stream=i)))
                r = self._read_reply(s, wire.RESUME, self.connect_timeout)
                if i == 0:
                    have = set(r.get("have", ()))
                socks.append(s)
        except BaseException:
            for s in socks:
                s.close()
            raise
        qs = [queue.Queue(maxsize=4) for _ in socks]
        errs: list = []
        wire_bytes = [0] * len(socks)

        def worker(i):
            s, q = socks[i], qs[i]
            while True:
                parts = q.get()
                if parts is None:
                    return
                if errs:
                    continue  # drain: another stream failed
                try:
                    wire.sendall_parts(s, parts)
                    wire_bytes[i] += sum(memoryview(p).nbytes for p in parts)
                except (ConnectionError, OSError) as e:
                    errs.append(e)

        ts = [threading.Thread(target=worker, args=(i,), daemon=True, name=f"pd-send-{i}") for i in range(len(socks))]
        for t in ts:
            t.start()
        kv_frames, n, exhausted = 0, 0, False
        try:
            while not errs:
                try:
                    kind, h, raw = next(it)
                except StopIteration:
                    exhausted = True
                    break
                parts = wire.data_frame_parts(kind, h, raw)
                key = wire.frame_key(kind, h)
                sent[key] = parts
                st.frames += 1
                st.bytes_payload += memoryview(raw).nbytes
                if kind == wire.KV_BLOCK:
                    kv_frames += 1
                    kv_blocks.add(int(h["block"]))
                if key in have:
                    st.skipped_on_resume += 1
                    continue
                qs[n % len(qs)].put(parts)
                n += 1
        finally:
            for q in qs:
                q.put(None)
            for t in ts:
                t.join()
            st.bytes_wire += sum(wire_bytes)
        if errs:
            for s in socks:
                s.close()
            raise ConnectionError(f"parallel stream failed: {errs[0]!r}")
        for s in socks[1:]:
            s.close()  # the receiver keeps their frames; END on the primary waits for any still draining
        return socks[0], set(sent) | have, exhausted, kv_frames

    @staticmethod
    def _send_parts(s: socket.socket, parts: list) -> None:
        wire.sendall_parts(s, parts)


def send_stream_file(path: str, host: str, port: int, **kw) -> SendStats:
    """Replay a recorded wire stream (wire.write_stream) to a receiver."""
    with open(path, "rb") as f:
        manifest, frames = wire.read_stream(f)
    return Sender(host, port, **kw).send_handoff(manifest, frames)
