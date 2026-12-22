"""Real RTX prefix-cache state from vLLM KV events (ZMQ PUB/SUB).

vLLM publishes ``KVEventBatch`` msgpack messages on ``--kv-events-config``:
``(topic, seq, payload)`` where payload is ``[ts, events, data_parallel_rank]``
and each event is a ``BlockStored`` / ``BlockRemoved`` / ``AllBlocksCleared``
dict (see ``vllm/distributed/kv_events.py``).  The router uses this to know the
actual full attention blocks the RTX prefix cache still holds, instead of the
capacity/LRU estimate in ``tracker.py``.

The index stores only a compact digest of each block's tokens, the parent
block hash and the KV cache group ids that still hold it.  A prompt prefix is
reported as held only when the stored parent->child chain matches the prompt's
blocks from position 0.  This is the attention-prefix hit the delta export
needs; the GDN state is always shipped by TT and the connector verifies the
real hit before importing.

If events are dropped (sequence gap, reconnect, ``AllBlocksCleared``) the index
is cleared: under-reporting a hit only sends more KV, never wrong KV.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from array import array

log = logging.getLogger("pd.router.kv_events")

try:
    import msgspec
except ImportError:  # pragma: no cover - host tests may run without it
    msgspec = None

try:
    import zmq
except ImportError:  # pragma: no cover - host tests may run without it
    zmq = None


def _hash_key(h):
    """Block hashes arrive as bytes (default) or int (VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES)."""
    if isinstance(h, (bytes, bytearray, memoryview)):
        return bytes(h)
    return h


def _digest(tokens) -> bytes:
    """Compact digest of one block's token ids (ids are 32-bit ints)."""
    a = array("I", (int(t) for t in tokens))
    return hashlib.blake2b(a.tobytes(), digest_size=8).digest()


class PrefixCacheIndex:
    """The RTX prefix cache as a token-block chain learned from KV events."""

    def __init__(self, max_blocks: int = 400_000):
        self.max_blocks = int(max_blocks)
        self._lock = threading.Lock()
        self._nodes: dict = {}  # hash -> [parent, block_size, digest, set(group_idx)]
        self._children: dict = {}  # (parent, block_size, digest) -> set(hash)
        self._block_sizes: set[int] = set()
        self._order: dict = {}  # hash -> touch counter (for cap eviction)
        self._touch = 0
        self.seen = False
        self.stats = {
            "batches": 0, "stored": 0, "removed": 0, "cleared": 0, "resets": 0,
            "dropped_events": 0, "blocks": 0, "block_sizes": [],
            "last_ts": None, "last_seq": None,
        }

    # -- events -----------------------------------------------------------------------------------------
    def reset(self) -> None:
        with self._lock:
            self._nodes.clear()
            self._children.clear()
            self._order.clear()
            self._block_sizes.clear()
            self.stats["blocks"] = 0
            self.stats["block_sizes"] = []
            self.seen = False
            self.stats["resets"] += 1

    def clear(self) -> None:
        """AllBlocksCleared: the engine has no cached blocks."""
        with self._lock:
            self._nodes.clear()
            self._children.clear()
            self._order.clear()
            self._block_sizes.clear()
            self.stats["blocks"] = 0
            self.stats["block_sizes"] = []
            self.seen = True
            self.stats["cleared"] += 1

    def apply_payload(self, payload: bytes) -> int:
        """Decode one msgpack KVEventBatch and apply it. Returns the number of events handled."""
        if msgspec is None:
            raise RuntimeError("msgspec is required to decode vLLM KV events")
        obj = msgspec.msgpack.decode(payload)
        return self.apply_batch(obj)

    def apply_batch(self, obj) -> int:
        # EventBatch is array_like: [ts, events, data_parallel_rank]; tolerate a dict too.
        if isinstance(obj, (list, tuple)):
            ts = obj[0] if obj else None
            events = obj[1] if len(obj) > 1 else []
        elif isinstance(obj, dict):
            ts = obj.get("ts")
            events = obj.get("events") or []
        else:
            events = []
            ts = None
        n = 0
        with self._lock:
            self.seen = True
            self.stats["batches"] += 1
            if ts is not None:
                self.stats["last_ts"] = ts
            for ev in events or ():
                if isinstance(ev, dict):
                    kind = ev.get("type") or ev.get("tag")
                else:
                    kind = type(ev).__name__
                if kind == "BlockStored":
                    self._stored(ev)
                    n += 1
                elif kind == "BlockRemoved":
                    self._removed(ev)
                    n += 1
                elif kind == "AllBlocksCleared":
                    self._clear_locked()
                    n += 1
                else:
                    self.stats["dropped_events"] += 1
        return n

    def _stored(self, ev) -> None:
        hashes = [_hash_key(h) for h in (ev.get("block_hashes") or ())]
        toks = ev.get("token_ids") or ()
        bs = int(ev.get("block_size") or 0)
        if not hashes or bs <= 0 or len(toks) < len(hashes) * bs:
            self.stats["dropped_events"] += 1
            return
        parent = _hash_key(ev.get("parent_block_hash"))
        g = ev.get("group_idx")
        g = -1 if g is None else g
        self._block_sizes.add(bs)
        for i, h in enumerate(hashes):
            block = tuple(toks[i * bs:(i + 1) * bs])
            d = _digest(block)
            node = self._nodes.get(h)
            if node is None:
                self._touch += 1
                self._order[h] = self._touch
                self._nodes[h] = [parent, bs, d, {g}]
                self._children.setdefault((parent, bs, d), set()).add(h)
            else:
                node[3].add(g)
            parent = h
            self.stats["stored"] += 1
        self._trim()
        self.stats["blocks"] = len(self._nodes)
        self.stats["block_sizes"] = sorted(self._block_sizes)

    def _removed(self, ev) -> None:
        g = ev.get("group_idx")
        g = -1 if g is None else g
        for h in (_hash_key(x) for x in (ev.get("block_hashes") or ())):
            node = self._nodes.get(h)
            if node is None:
                continue
            node[3].discard(g)
            self.stats["removed"] += 1
            if not node[3]:
                self._drop_locked(h)
        self.stats["blocks"] = len(self._nodes)

    def _clear_locked(self) -> None:
        self._nodes.clear()
        self._children.clear()
        self._order.clear()
        self._block_sizes.clear()
        self.stats["blocks"] = 0
        self.stats["block_sizes"] = []
        self.stats["cleared"] += 1

    def _drop_locked(self, h) -> None:
        node = self._nodes.pop(h, None)
        if node is None:
            return
        self._order.pop(h, None)
        parent, bs, d, _ = node
        key = (parent, bs, d)
        s = self._children.get(key)
        if s is not None:
            s.discard(h)
            if not s:
                self._children.pop(key, None)

    def _trim(self) -> None:
        while len(self._nodes) > self.max_blocks and self._order:
            h = min(self._order, key=self._order.get)
            self._drop_locked(h)

    # -- query ------------------------------------------------------------------------------------------
    def held(self, tokens) -> int:
        """Longest prefix of ``tokens`` whose full blocks form a stored chain from position 0."""
        toks = list(tokens)
        with self._lock:
            best = 0
            for bs in self._block_sizes:
                nblocks = len(toks) // bs
                if nblocks <= best // bs:
                    continue
                frontier = {None}
                matched = 0
                for i in range(nblocks):
                    d = _digest(toks[i * bs:(i + 1) * bs])
                    nxt = set()
                    for parent in frontier:
                        nxt.update(self._children.get((parent, bs, d), ()))
                    if not nxt:
                        break
                    matched += 1
                    frontier = nxt
                best = max(best, matched * bs)
            return best

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self.stats, blocks=len(self._nodes), block_sizes=sorted(self._block_sizes),
                        seen=self.seen)


class KVEventSubscriber:
    """Background ZMQ SUB consumer feeding a PrefixCacheIndex."""

    def __init__(self, endpoint: str, index: PrefixCacheIndex | None = None, topic: str = ""):
        self.endpoint = endpoint
        self.index = index or PrefixCacheIndex()
        self.topic = topic or ""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.stats = {"connected": 0, "batches": 0, "gaps": 0, "errors": 0, "last_error": None}

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if zmq is None:
            raise RuntimeError("pyzmq is required for --kv-events-endpoint")
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="pd-kv-events", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run(self) -> None:
        ctx = zmq.Context.instance()
        sock = None
        expected_seq = None
        try:
            while not self._stop.is_set():
                if sock is None:
                    sock = ctx.socket(zmq.SUB)
                    sock.setsockopt(zmq.LINGER, 0)
                    sock.setsockopt(zmq.RCVHWM, 100_000)
                    try:
                        sock.connect(self.endpoint)
                        sock.setsockopt_string(zmq.SUBSCRIBE, self.topic)
                        self.stats["connected"] += 1
                        expected_seq = None
                        self.index.reset()  # missed events while disconnected: under-report, never over-report
                    except Exception as e:  # noqa: BLE001
                        self.stats["errors"] += 1
                        self.stats["last_error"] = f"{type(e).__name__}: {e}"
                        log.warning("KV events connect %s failed: %s", self.endpoint, e)
                        sock.close(linger=0)
                        sock = None
                        self._stop.wait(1.0)
                        continue
                try:
                    if not sock.poll(200):
                        continue
                    frames = sock.recv_multipart()
                except Exception as e:  # noqa: BLE001
                    self.stats["errors"] += 1
                    self.stats["last_error"] = f"{type(e).__name__}: {e}"
                    log.warning("KV events receive failed: %s", e)
                    try:
                        sock.close(linger=0)
                    except Exception:  # noqa: BLE001
                        pass
                    sock = None
                    self._stop.wait(1.0)
                    continue
                if len(frames) < 2:
                    continue
                # Publisher sends (topic, seq, payload). A 2-frame message is treated as (seq, payload).
                if len(frames) >= 3:
                    seq_b, payload = frames[-2], frames[-1]
                else:
                    seq_b, payload = frames[-2], frames[-1]
                try:
                    seq = int.from_bytes(seq_b, "big", signed=True) if isinstance(seq_b, (bytes, bytearray)) else None
                except Exception:  # noqa: BLE001
                    seq = None
                if seq is not None:
                    if expected_seq is not None and seq != expected_seq:
                        self.stats["gaps"] += 1
                        self.index.reset()
                        log.warning("KV events sequence gap: expected %s got %s; clearing prefix index",
                                    expected_seq, seq)
                    expected_seq = seq + 1
                try:
                    n = self.index.apply_payload(payload)
                    self.stats["batches"] += 1
                    self.stats["last_error"] = None
                except Exception as e:  # noqa: BLE001
                    self.stats["errors"] += 1
                    self.stats["last_error"] = f"{type(e).__name__}: {e}"
                    log.warning("KV events decode failed: %s", e)
        finally:
            if sock is not None:
                try:
                    sock.close(linger=0)
                except Exception:  # noqa: BLE001
                    pass

    def snapshot(self) -> dict:
        return dict(self.stats, index=self.index.snapshot())
