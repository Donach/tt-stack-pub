# SPDX-License-Identifier: Apache-2.0
"""QWEN36_PD_EXPORT: the TT-prefill side of the P/D split (docs/PD-SPLIT-DESIGN.md §8.6 step 5, wire format v1 in
docs/PD-BUILD-CONTRACT.md).

A request marked for export (``kv_transfer_params={"pd_export": {...}}`` in the OpenAI body, which vLLM 0.26 carries
in ``sampling_params.extra_args["kv_transfer_params"]``) streams wire-format-v1 frames over one TCP connection to a
receiver (per-request ``target`` "host:port", else ``QWEN36_PD_EXPORT_TARGET``):

  MANIFEST  at the request's first prefill step;
  KV_BLOCK  per finished 2048-token block of the prompt past ``prefix_tokens``, 64 frames per block (16 attention
            layers x K/V x 2 cards), each the raw packed bfp8_b (K) / bfp4_b (V) tile stream of one cache on one card
            ([nkv_local*2048, 256], ``pdsplit.unpack_tiles`` input). The bytes are the S12P host tier's staged copy
            of the block (``TierBackend``: tensor-args slice + D2H through the fixed staging ring). A block the tier
            staged in this step is exported from the tier's own slot bytes (no device work at all); a block the tier
            did not stage in this step (already offloaded by an earlier request, a device prefix hit, the prompt's last
            partial block) goes through the same ``TierBackend.store_block`` program into fresh host bytes.
  GDN_STATE at the final prefill step: per card and GDN layer the live recurrent state ``rec`` (bf16 [24, 128, 128],
            TT order [Nv_local, Dk, Dv]) and the K=4 conv rows ``conv`` (bf16 [4, 5120] = the 4 conv-state rows of TT's
            ``conv_states`` in list order, each [qkv_dim_tp] in the card's channel order). It is the state after the
            request's whole prompt, i.e. ``state_pos == n_tokens``: the router sends the prompt minus its last token
            (the N-1 rule, design §4.3) and asks for one output token, which it discards.
  MTP_KV    (wire v1.1, QWEN36_PD_EXPORT_MTP=1 and the request's ``pd_export.mtp_kv``): at the final step, per prompt
            block the MTP warm span covered (QWEN36_MTP_WARM_TAIL_SPAN; the whole prompt when it is <= k*2048) and
            card, the MTP draft layer's K (bfp8_b) and V (bfp4_b) block, packed like KV_BLOCK. Row p = the MTP layer's
            KV of (h_p, tok_{p+1}) with RoPE at p, which is vLLM's drafter convention; the last row pairs h_{n-1} with
            ``pd_export.next_token`` (the prompt token TT was not given) instead of TT's argmax. END lists the blocks
            sent (``mtp_kv_blocks``).
  END       ``{"blocks": n, "ok": true}``; ERROR ``{"error": ...}`` if the request ends before its final step.

Off the critical path: the engine thread only stages bytes (which the host tier does for every prompt block anyway),
takes the final GDN readback (export requests only) and hands references to a per-request sender thread, which
hashes (xxh64) and writes the frames. Requests without the marker pay a dict lookup per prefill row.

Boot self-test (refuses the boot on any miss): a pattern block written into the device pool and a pattern GDN state
written into a decode slot are exported through the served code path to a loopback receiver; the received frames
must decode (the pdsplit unpack, vendored below and unit-tested equal to tools/pd-split/pdsplit.py) to exactly the
values ttnn holds, and the GDN bytes must equal the pattern bitwise. In the same boot a second pattern and a
card-swapped decode must DIFFER (the wrong-input branch). QWEN36_PD_EXPORT_MUSTFAIL=1 swaps the cards of every KV
frame and shifts the GDN layers by one, which the self-test must refuse.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import queue
import socket
import struct
import threading
import time
from typing import Any

try:
    from vllm_tt_plugin.logger import init_tt_logger as _init_logger
except ImportError:  # host tests
    import logging

    def _init_logger(name):
        return logging.getLogger(name)

logger = _init_logger(__name__)

ENV = "QWEN36_PD_EXPORT"
ENV_VISUAL = "QWEN36_PD_VISUAL_EXPORT"
ENV_TARGET = "QWEN36_PD_EXPORT_TARGET"
ENV_MUSTFAIL = "QWEN36_PD_EXPORT_MUSTFAIL"
ENV_CONNECT_S = "QWEN36_PD_EXPORT_CONNECT_S"
# Hardening (review of tt-stack #363):
# - ENV_ALLOW: comma list of "host:port" export targets a request may name (plus ENV_TARGET); any other target is
#   refused and that request is not exported. Unset and ENV_TARGET unset: no request can export.
# - ENV_SEND_S: socket timeout of every send / connect-side read after connect (default 30 s). A receiver that stops
#   reading fails the session (no resume: a stuck receiver is not a dropped connection); its pins are released.
# - ENV_MAX_SESSIONS: live export sessions per process (default 16); a request beyond it is not exported.
# - ENV_MAX_QUEUED_MB: bytes queued for the wire over all sessions (default 4096 MiB); an item that would exceed it
#   fails its session (released at once, never queued). This caps queued payload, not the D2H staging that
#   _after_prefill performs before queueing the frames.
ENV_ALLOW = "QWEN36_PD_EXPORT_TARGET_ALLOW"
ENV_SEND_S = "QWEN36_PD_EXPORT_SEND_S"
ENV_MAX_SESSIONS = "QWEN36_PD_EXPORT_MAX_SESSIONS"
ENV_MAX_QUEUED_MB = "QWEN36_PD_EXPORT_MAX_QUEUED_MB"
DEFAULT_MAX_QUEUED_MB = "4096"  # compatibility default; long-context arms must select their budget explicitly

WIRE_VERSION = 1
WIRE_MINOR = 1  # v1.1: MTP_KV frames (kind 9), only on requests that ask for them
LAYOUT_VERSION = 1
KIND_MANIFEST, KIND_KV_BLOCK, KIND_GDN_STATE, KIND_MTP_TAIL, KIND_END, KIND_ERROR = 1, 2, 3, 4, 5, 6
KIND_MTP_KV = 9
DATA_KINDS = (KIND_KV_BLOCK, KIND_GDN_STATE, KIND_MTP_TAIL, KIND_MTP_KV)
# QWEN36_PD_EXPORT_MTP=1 (round 3): the exporter can ship the MTP draft layer's KV over the warmed prompt (MTP_KV frames)
# to requests that ask for it (pd_export.mtp_kv); needs QWEN36_MTP_WARM_TAIL_SPAN and the prefix-cache warm path.
ENV_MTP = "QWEN36_PD_EXPORT_MTP"
# Receiver -> sender replies (stream B's transport, docs/PD-BUILD-CONTRACT.md): RESUME {"req_id", "have": [frame keys]}
# answers every MANIFEST (the sender skips frames in "have"), DONE {"req_id", "ok", "missing"} answers END.
KIND_RESUME, KIND_DONE = 7, 8
ENV_REPLY_S = "QWEN36_PD_EXPORT_REPLY_S"
ENV_RETRIES = "QWEN36_PD_EXPORT_RETRIES"  # reconnect-and-resume attempts after a dropped connection (default 3)
# Wire order across concurrent exports (default 1, round 2): before every data frame a session yields while an OLDER
# live session has a frame ready, so the oldest request's handoff completes first instead of all of them finishing
# together (pd-e2e B4/B8 32k: fair sharing made the first stream's TTFT 44 s / 96 s). Work-conserving: a younger
# session sends whenever every older one is waiting for its next prefill block. 0 = the old fair sharing.
ENV_FIFO = "QWEN36_PD_EXPORT_FIFO"
FRAME_HDR = struct.Struct("<IQ")  # u32 kind | u64 len
TT_BLOCK = 2048
TILE_BYTES = {1088: "bfp8_b", 576: "bfp4_b", 2048: "bf16"}  # bytes per 32x32 tile -> format


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def mustfail() -> bool:
    return os.environ.get(ENV_MUSTFAIL, "0") == "1"


def mtp_enabled() -> bool:
    return os.environ.get(ENV_MTP, "0") == "1"


# QWEN36_PD_EXPORT_CKPT_ROWS=1 (pp32k 2026-11-08): with QWEN36_PREFIX_CKPT_DEFER, the runner resolves IN-STEP only the
# staged final GDN checkpoints of export-marked rows (after_prefill ships those now). Every other row keeps the
# deferred readback at the next engine step, as on the non-export production arm. 0 (default) = the old behaviour:
# any staged checkpoint in an export process resolves every row in-step.
ENV_CKPT_ROWS = "QWEN36_PD_EXPORT_CKPT_ROWS"


def resolve_staged(model, snap):
    """QWEN36_PREFIX_CKPT_DEFER: with the checkpoint pool on, prefix_cache_snapshot() STAGES a slot on the device and
    returns a StagedRef. The final GDN frame needs host bytes now, so read a staged one back in-step (w1 2026-11-09:
    the fallback path for a final row without plan.checkpoint shipped a StagedRef -> TypeError, export aborted)."""
    if type(snap).__name__ == "StagedRef":
        return model.prefix_ckpt_resolve([snap])[0]
    return snap


def ckpt_rows_enabled() -> bool:
    return os.environ.get(ENV_CKPT_ROWS, "0") == "1"


# ---------------------------------------------------------------------------------------------------------------
# xxh64 (the contract's per-frame hash). The serving image has no python xxhash module but ships libxxhash.so.0; the
# zstd library exports the same function as ZSTD_XXH64. Fail closed if neither exists.
# ---------------------------------------------------------------------------------------------------------------

_XXH = None


def _load_xxh():
    global _XXH
    if _XXH is not None:
        return _XXH
    try:
        import xxhash  # type: ignore

        _XXH = ("py", lambda mv: xxhash.xxh64_intdigest(mv))
        return _XXH
    except ImportError:
        pass
    cands = [os.environ.get("PD_XXHASH_LIB", ""), "libxxhash.so.0", "libxxhash.so", ctypes.util.find_library("xxhash")]
    for name, sym in [(c, "XXH64") for c in cands if c] + [("libzstd.so.1", "ZSTD_XXH64")]:
        try:
            lib = ctypes.CDLL(name)
            fn = getattr(lib, sym)
        except (OSError, AttributeError):
            continue
        fn.restype = ctypes.c_uint64
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64]

        def h(mv, fn=fn):
            mv = memoryview(mv).cast("B")
            n = mv.nbytes
            if n == 0:
                return int(fn(None, 0, 0))
            if not mv.readonly:  # no copy, no numpy (the stand-alone receiver)
                return int(fn(ctypes.addressof((ctypes.c_char * n).from_buffer(mv)), n, 0))
            import numpy as np

            return int(fn(np.frombuffer(mv, dtype=np.uint8).ctypes.data, n, 0))

        _XXH = (f"{name}:{sym}", h)
        return _XXH
    raise RuntimeError(f"{ENV}: no xxh64 implementation (python xxhash, libxxhash.so.0 or libzstd ZSTD_XXH64)")


def xxh64_hex(buf) -> str:
    return f"{_load_xxh()[1](buf):016x}"


# ---------------------------------------------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------------------------------------------


def _as_mv(raw) -> memoryview:
    if hasattr(raw, "numpy"):  # torch tensor (CPU, contiguous)
        raw = raw.numpy()
    return memoryview(raw).cast("B")


def encode_frame(kind: int, header: dict | None, raw=None) -> tuple[bytes, memoryview | None]:
    """-> (prefix bytes, raw payload view). JSON-only kinds (MANIFEST/END/ERROR) carry the JSON as the payload; the
    data kinds carry header JSON + b"\\n" + raw bytes."""
    hj = json.dumps(header or {}, separators=(",", ":")).encode()
    if raw is None:
        return FRAME_HDR.pack(kind, len(hj)) + hj, None
    mv = _as_mv(raw)
    return FRAME_HDR.pack(kind, len(hj) + 1 + mv.nbytes) + hj + b"\n", mv


def _recv_exact(sock_or_file, n: int, into: bytearray | None = None) -> bytes | bytearray:
    buf = into if into is not None else bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        if hasattr(sock_or_file, "recv_into"):
            k = sock_or_file.recv_into(mv[got:], n - got)
        else:
            k = sock_or_file.readinto(mv[got:])
        if not k:
            raise EOFError(f"stream ended after {got}/{n} bytes")
        got += k
    return buf


def frame_key(kind: int, h: dict) -> str:
    """Stream B's resume key of a data frame (transport/wire.py)."""
    if kind == KIND_KV_BLOCK:
        return f"kv/{int(h['block'])}/{int(h['card'])}/{int(h['layer'])}/{h['which']}"
    if kind == KIND_GDN_STATE:
        return f"gdn/{int(h['card'])}/{int(h['layer'])}/{h['part']}"
    if kind == KIND_MTP_KV:
        return f"mtp_kv/{int(h['block'])}/{int(h['card'])}/{h['which']}"
    return "mtp"


def expected_keys(man: dict, end: dict | None = None) -> set:
    bs, n, p, cards = int(man["tt_block"]), int(man["n_tokens"]), int(man.get("prefix_tokens", 0)), int(man["cards"])
    keys = set()
    if man.get("kv") and n > p:
        keys |= {f"kv/{b}/{c}/{l}/{w}" for b in range(p // bs, -(-n // bs)) for c in range(cards)
                 for l in range(int(man["kv"]["layers"])) for w in ("k", "v")}
    if man.get("gdn"):
        keys |= {f"gdn/{c}/{l}/{part}" for c in range(cards) for l in range(int(man["gdn"]["layers"]))
                 for part in ("rec", "conv")}
    if man.get("mtp_tail"):
        keys.add("mtp")
    if man.get("mtp_kv"):
        blocks = (end or {}).get("mtp_kv_blocks", man["mtp_kv"].get("blocks") or [])
        keys |= {f"mtp_kv/{int(b)}/{c}/{w}" for b in blocks for c in range(cards) for w in ("k", "v")}
    return keys


def json_frame(kind: int, obj: dict) -> bytes:
    return encode_frame(kind, obj)[0]


def read_frames(stream, verify: bool = True, reply=None):
    """Yield (kind, header dict, raw bytes | None) until END/ERROR (inclusive) or EOF. verify: check xxh64 of every
    data frame against its header (raises ValueError on a mismatch). reply: a socket to answer MANIFEST with RESUME
    (have = []) and END with DONE (missing = expected keys not received), as stream B's receiver does."""
    man, seen = None, set()
    while True:
        try:
            hdr = _recv_exact(stream, FRAME_HDR.size)
        except EOFError:
            return
        kind, n = FRAME_HDR.unpack(bytes(hdr))
        payload = _recv_exact(stream, n)
        if kind in DATA_KINDS:
            i = payload.index(b"\n")
            header, raw = json.loads(bytes(payload[:i])), memoryview(payload)[i + 1:]
            if verify and xxh64_hex(raw) != header.get("xxh64"):
                raise ValueError(f"xxh64 mismatch in frame kind {kind} {header}")
            seen.add(frame_key(kind, header))
            yield kind, header, raw
        else:
            obj = json.loads(bytes(payload))
            if kind == KIND_MANIFEST:
                man = obj
                if reply is not None:
                    reply.sendall(json_frame(KIND_RESUME, {"req_id": obj.get("req_id"), "have": []}))
            elif kind == KIND_END and reply is not None:
                missing = sorted(expected_keys(man, obj) - seen) if man else ["manifest"]
                reply.sendall(json_frame(KIND_DONE, {"req_id": (man or {}).get("req_id"), "ok": not missing,
                                                     "missing": missing[:64]}))
            yield kind, obj, None
        if kind in (KIND_END, KIND_ERROR):
            return


# ---------------------------------------------------------------------------------------------------------------
# Decode (vendored from tools/pd-split/pdsplit.py: unpack_tiles + tt_block_to_tokens; the container does not carry
# tools/. tools/pd-split/test_pd_export.py asserts both stay identical to pdsplit.)
# ---------------------------------------------------------------------------------------------------------------


def unpack_tiles(words, R: int, C: int, fmt: str):
    import numpy as np

    W = {"bfp4_b": 3, "bfp8_b": 7}[fmt]
    bits = W + 1
    per = 32 // bits
    tr, tc = R // 32, C // 32
    if R % 32 or C % 32:
        raise ValueError(f"[{R}, {C}] is not tile aligned")
    words = np.ascontiguousarray(words, dtype=np.uint32)
    tile_words = 16 + 1024 // per
    if words.size != tr * tc * tile_words:
        raise ValueError(f"{words.size} words, want {tr * tc * tile_words} for [{R}, {C}] {fmt}")
    t = words.reshape(tr, tc, tile_words)
    exps = t[..., :16].copy().view(np.uint8).reshape(tr, tc, 2, 2, 16)
    mw = t[..., 16:]
    shifts = np.arange(per, dtype=np.uint32) * bits
    codes = ((mw[..., None] >> shifts) & ((1 << bits) - 1)).reshape(tr, tc, 2, 2, 16, 16)
    mag = (codes & ((1 << W) - 1)).astype(np.float32)
    sign = np.where((codes >> W) & 1, np.float32(-1.0), np.float32(1.0))
    scale = np.ldexp(np.float32(1.0), exps.astype(np.int32) - 127 - (W - 1)).astype(np.float32)[..., None]
    v = sign * mag * scale
    return np.ascontiguousarray(v.transpose(0, 2, 4, 1, 3, 5)).reshape(R, C)


def tt_block_to_tokens(card_words: list, fmt: str, nkv_local: int = 2, bs: int = 2048, hd: int = 256):
    import numpy as np

    per_card = [unpack_tiles(w, nkv_local * bs, hd, fmt).reshape(nkv_local, bs, hd) for w in card_words]
    return np.ascontiguousarray(np.concatenate(per_card, axis=0).transpose(1, 0, 2))


def _words(raw):
    import numpy as np

    return np.frombuffer(raw, dtype=np.uint32)


# ---------------------------------------------------------------------------------------------------------------
# Sender: one thread per exported request (one TCP stream per request, per the contract)
# ---------------------------------------------------------------------------------------------------------------


def parse_target(t: str) -> tuple[str, int]:
    host, _, port = str(t).rpartition(":")
    if not host or not port.isdigit() or not 0 < int(port) < 65536:
        raise ValueError(f"{ENV}: target {t!r} is not host:port")
    return host.strip("[]"), int(port)


def allowed_targets() -> set:
    """The (host, port) pairs a request may export to: ENV_TARGET plus every entry of ENV_ALLOW (malformed entries
    are logged and ignored)."""
    out = set()
    for t in [os.environ.get(ENV_TARGET, "")] + os.environ.get(ENV_ALLOW, "").split(","):
        t = t.strip()
        if not t:
            continue
        try:
            out.add(parse_target(t))
        except ValueError as e:
            logger.warning(f"{ENV}: ignoring allowlist entry: {e}")
    return out


def _send_s() -> float:
    try:
        v = float(os.environ.get(ENV_SEND_S, "30"))
    except ValueError:
        v = 30.0
    return v if v > 0 else 30.0


def _item_bytes(item) -> int:
    """Payload bytes of an export queue item (the frames' raw tensors / buffers)."""
    try:
        if item[0] == "kv":
            frames = item[2]
        elif item[0] in ("gdn", "mtp"):
            frames = item[1]
        else:
            return 0
        return int(sum(_as_mv(raw).nbytes for _, raw in frames))
    except Exception:  # noqa: BLE001 - accounting never fails an export
        return 0


def max_queued_bytes() -> int:
    """One parser for admission and the boot banner; <=0 retains the legacy unlimited setting."""
    return int(float(os.environ.get(ENV_MAX_QUEUED_MB, DEFAULT_MAX_QUEUED_MB)) * (1 << 20))


class _Budget:
    """Bytes queued for the wire over all sessions of this process (ENV_MAX_QUEUED_MB)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.queued = 0
        self.peak = 0

    def take(self, n: int) -> bool:
        cap = max_queued_bytes()
        with self.lock:
            if n and cap > 0 and self.queued + n > cap:
                return False
            self.queued += n
            self.peak = max(self.peak, self.queued)
            return True

    def give(self, n: int) -> None:
        with self.lock:
            self.queued = max(0, self.queued - n)


_BUDGET = _Budget()


class _WireOrder:
    """Oldest-first wire priority across the live ExportSessions of this process (see ENV_FIFO)."""

    def __init__(self):
        self.cv = threading.Condition()
        self.live: list = []  # sessions in creation order
        self.stats = {"yields": 0, "yield_s": 0.0}

    def register(self, sess) -> None:
        with self.cv:
            self.live.append(sess)

    def unregister(self, sess) -> None:
        with self.cv:
            if sess in self.live:
                self.live.remove(sess)
            self.cv.notify_all()

    def poke(self) -> None:
        with self.cv:
            self.cv.notify_all()

    def wait_turn(self, sess) -> None:
        t0 = None
        with self.cv:
            while True:
                try:
                    older = self.live[: self.live.index(sess)]
                except ValueError:
                    return
                if not any(o.has_ready() for o in older):
                    break
                if t0 is None:
                    t0 = time.monotonic()
                    self.stats["yields"] += 1
                self.cv.wait(timeout=0.05)
        if t0 is not None:
            dt = time.monotonic() - t0
            self.stats["yield_s"] += dt
            sess.stats["fifo_wait_s"] = sess.stats.get("fifo_wait_s", 0.0) + dt


_ORDER = _WireOrder()


def fifo_enabled() -> bool:
    return os.environ.get(ENV_FIFO, "1") == "1"


class ExportSession:
    """Frames for one request. The engine thread enqueues; the sender thread connects, hashes and writes. Never raises
    into the engine: a send failure is logged, the queue is drained (releasing pins) and later puts are dropped."""

    def __init__(self, req_id: str, target: tuple[str, int], release=None, sock_factory=None, pins=None):
        self.req_id = req_id
        self.pins = pins  # () -> tier slots pinned by all exports now (logged at the session's end)
        self.target = target
        self.q: queue.Queue = queue.Queue()
        self.release = release or (lambda item: None)
        self.sock_factory = sock_factory
        self.failed: str | None = None
        self.closed = False  # the sender thread has exited: later puts are released, not queued
        self._plock = threading.Lock()
        self.stats = {"frames": 0, "bytes": 0, "hash_s": 0.0, "send_s": 0.0, "kv_blocks": 0, "gdn_frames": 0,
                      "mtp_frames": 0, "t_first_put": None, "t_end": None}
        self.done = threading.Event()
        self._counted: set = set()
        self._sending: list = []
        self._busy = False
        self.fifo = fifo_enabled()
        if self.fifo:
            _ORDER.register(self)
        self.thread = threading.Thread(target=self._run, name=f"pd-export-{req_id[:16]}", daemon=True)
        self.thread.start()

    def has_ready(self) -> bool:
        """A frame is queued or being sent (read by younger sessions' threads; see _WireOrder)."""
        return self._busy or self.q.qsize() > 0

    # engine side -----------------------------------------------------------------------------------------------
    def put(self, item: tuple) -> None:
        """Queue an item for the sender. Never raises. A failed session's data items, and a data item over the queued-
        bytes cap (which fails the session), are released at once instead of queued; control items always queue (the
        sender thread must see its end)."""
        if self.stats["t_first_put"] is None:
            self.stats["t_first_put"] = time.monotonic()
        n = _item_bytes(item)
        with self._plock:
            if not self.closed and not (n and (self.failed is not None or not _BUDGET.take(n))):
                self.q.put((item, n))
                queued = True
            else:
                queued = False
        if queued:
            if self.fifo:
                _ORDER.poke()
            return
        if n and not self.closed:
            if self.failed is None:
                self.failed = (f"queued-bytes cap: {(_BUDGET.queued + n) / (1 << 20):.0f} MiB > {ENV_MAX_QUEUED_MB}="
                               f"{os.environ.get(ENV_MAX_QUEUED_MB, DEFAULT_MAX_QUEUED_MB)}")
                logger.warning(f"{ENV} send failed req={self.req_id}: {self.failed}")
        try:
            self.release(item)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"{ENV} release failed req={self.req_id}: {type(e).__name__}: {e}")

    # sender side -----------------------------------------------------------------------------------------------
    def _connect(self):
        if self.sock_factory is not None:
            return self.sock_factory()
        s = socket.create_connection(self.target, timeout=float(os.environ.get(ENV_CONNECT_S, "10")))
        s.settimeout(_send_s())  # a receiver that stops reading fails the send instead of blocking it forever
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            # PD_SOCK_BUF_MB (default 8): 40 GbE needs ~BDP-sized buffers; the kernel caps at net.core.wmem_max
            buf = int(float(os.environ.get("PD_SOCK_BUF_MB", "8")) * (1 << 20))
            if buf > 0:  # 0 = kernel autotuning
                s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, buf)
        except OSError:
            pass
        return s

    def _send(self, sock, kind, header, raw=None):
        if raw is not None and self.fifo:
            _ORDER.wait_turn(self)
        if raw is not None:
            raw = _as_mv(raw)
            t0 = time.perf_counter()
            header = dict(header, xxh64=xxh64_hex(raw))
            self.stats["hash_s"] += time.perf_counter() - t0
        pre, mv = encode_frame(kind, header, raw)
        t0 = time.perf_counter()
        sock.sendall(pre)
        if mv is not None:
            sock.sendall(mv)
        self.stats["send_s"] += time.perf_counter() - t0
        self.stats["frames"] += 1
        self.stats["bytes"] += len(pre) + (mv.nbytes if mv is not None else 0)

    def _resume(self, err: Exception):
        """Reconnect after a dropped connection (wire v1 resume, PD-BUILD-CONTRACT): re-send the MANIFEST, read RESUME
        `have`; every frame already sent and released must be in `have` (the staged ring slot may be reused, so it
        cannot be re-sent); the current item is then re-emitted minus the frames the receiver holds."""
        self.stats["reconnects"] = self.stats.get("reconnects", 0) + 1
        time.sleep(min(0.2 * self.stats["reconnects"], 2.0))
        sock = self._connect()
        self._send(sock, KIND_MANIFEST, self.manifest)
        r = self._reply(sock, KIND_RESUME, float(os.environ.get(ENV_REPLY_S, "10")))
        if r is None:
            raise RuntimeError(f"no RESUME after reconnect ({err})")
        self.have = set(r.get("have") or [])
        lost = [k for k in self.released_keys if k not in self.have]
        if lost:
            raise RuntimeError(f"connection lost ({err}); receiver lacks {len(lost)} released frames, e.g. {lost[:4]}")
        logger.info(f"{ENV} resumed req={self.req_id} after {err}: receiver holds {len(self.have)} frames")
        return sock

    def _run(self):
        sock = None
        retries = int(os.environ.get(ENV_RETRIES, "3"))
        self.manifest = None
        self.released_keys: list = []
        while True:
            item, nbytes = self.q.get()
            self._busy = True
            try:
                if item[0] == "close":
                    break
                if self.failed is None:
                    if item[0] == "manifest":
                        self.manifest = item[1]
                    while True:
                        try:
                            if sock is None:
                                sock = self._connect()
                            self._sending = []
                            self._emit(sock, item)
                            break
                        except (ConnectionError, OSError, socket.timeout) as e:
                            if isinstance(e, socket.timeout):
                                raise RuntimeError(f"send timed out after {_send_s():.0f} s ({ENV_SEND_S}): the "
                                                   "receiver stopped reading") from e
                            if sock is not None:
                                try:
                                    sock.close()
                                except OSError:
                                    pass
                                sock = None
                            if self.manifest is None or item[0] == "manifest" and not self.stats["frames"] \
                                    or self.stats.get("reconnects", 0) >= retries:
                                raise
                            sock = self._resume(e)
                            if item[0] == "manifest":
                                break
                    self.released_keys.extend(getattr(self, "_sending", []))
            except Exception as e:  # noqa: BLE001 - never kill the engine; report and drop the rest
                self.failed = f"{type(e).__name__}: {e}"
                logger.warning(f"{ENV} send failed req={self.req_id} target={self.target}: {self.failed}")
            finally:
                try:
                    self.release(item)
                except Exception as e:  # noqa: BLE001
                    logger.warning(f"{ENV} release failed req={self.req_id}: {type(e).__name__}: {e}")
                _BUDGET.give(nbytes)
                self._busy = False
                if self.fifo:
                    _ORDER.poke()
            if item[0] in ("end", "error"):
                break
        self._drain_queue()
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_WR)
                sock.close()
            except OSError:
                pass
        self.stats["t_end"] = time.monotonic()
        self._busy = False
        if self.fifo:
            _ORDER.unregister(self)
        with self._plock:
            self.closed = True
        self._drain_queue()  # an item put while the thread was closing
        self.done.set()
        st = self.stats
        wall = (st["t_end"] - st["t_first_put"]) if st["t_first_put"] else 0.0
        logger.info(f"{ENV} {'FAILED' if self.failed else 'sent'} req={self.req_id} target={self.target[0]}:"
                    f"{self.target[1]} frames={st['frames']} bytes={st['bytes']} kv_blocks={st['kv_blocks']} "
                    f"mtp_frames={st['mtp_frames']} reconnects={st.get('reconnects', 0)} wall_s={wall:.3f} send_s={st['send_s']:.3f} "
                    f"hash_s={st['hash_s']:.3f} fifo_wait_s={st.get('fifo_wait_s', 0.0):.3f} "
                    f"MB/s={(st['bytes'] / 1e6 / wall) if wall > 0 else 0:.1f}"
                    + (f" error={self.failed}" if self.failed else "")
                    + (f" pins_now={self._pins_now()} queued_mb={_BUDGET.queued / (1 << 20):.1f}" if self.pins else ""))

    def _pins_now(self):
        try:
            return self.pins()
        except Exception:  # noqa: BLE001
            return "?"

    def _drain_queue(self) -> None:
        """Release whatever is still queued (a failed, aborted or closed session) and return its bytes to the budget."""
        while True:
            try:
                item, n = self.q.get_nowait()
            except queue.Empty:
                break
            try:
                self.release(item)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"{ENV} release failed req={self.req_id}: {type(e).__name__}: {e}")
            _BUDGET.give(n)

    def _reply(self, sock, want: int, timeout: float) -> dict | None:
        """Read one reply frame (RESUME / DONE) within timeout; None if the receiver sends none (a plain receiver)."""
        if self._busy:  # waiting on the receiver, not using the wire: younger sessions may send meanwhile
            self._busy = False
            if self.fifo:
                _ORDER.poke()
        sock.settimeout(timeout)
        try:
            hdr = _recv_exact(sock, FRAME_HDR.size)
            kind, n = FRAME_HDR.unpack(bytes(hdr))
            obj = json.loads(bytes(_recv_exact(sock, n)))
        except (socket.timeout, EOFError, OSError):
            return None
        finally:
            sock.settimeout(_send_s())
        if kind == KIND_ERROR:
            raise RuntimeError(f"receiver ERROR: {obj}")
        return obj if kind == want else None

    def _emit(self, sock, item):
        kind = item[0]
        wait = float(os.environ.get(ENV_REPLY_S, "10"))
        if kind == "manifest":
            self._send(sock, KIND_MANIFEST, item[1])
            r = self._reply(sock, KIND_RESUME, wait)
            self.have = set((r or {}).get("have") or [])
            self.stats["resume_reply"] = r is not None
            self.stats["skipped"] = 0
        elif kind == "kv":
            _, block, frames = item[:3]
            have = getattr(self, "have", set())
            for hdr, raw in frames:
                h = dict(hdr, block=block)
                key = frame_key(KIND_KV_BLOCK, h)
                if key in self._sending:
                    continue  # re-emit after a resume: already sent on the new connection
                if have and key in have:
                    self.stats["skipped"] += 1
                    continue
                self._send(sock, KIND_KV_BLOCK, h, raw)
                self._sending.append(key)
                self._counted.add(key)
            self.stats["kv_frames"] = sum(1 for k in self._counted if k.startswith("kv/"))
            self.stats["kv_blocks"] = len({k.split("/")[1] for k in self._counted if k.startswith("kv/")})
        elif kind == "gdn":
            have = getattr(self, "have", set())
            for hdr, raw in item[1]:
                key = frame_key(KIND_GDN_STATE, hdr)
                if key in self._sending:
                    continue
                if have and key in have:
                    self.stats["skipped"] += 1
                    continue
                self._send(sock, KIND_GDN_STATE, hdr, raw)
                self._sending.append(key)
                self._counted.add(key)
            self.stats["gdn_frames"] = sum(1 for k in self._counted if k.startswith("gdn/"))
        elif kind == "mtp":
            have = getattr(self, "have", set())
            for hdr, raw in item[1]:
                key = frame_key(KIND_MTP_KV, hdr)
                if key in self._sending:
                    continue
                if have and key in have:
                    self.stats["skipped"] += 1
                    continue
                self._send(sock, KIND_MTP_KV, hdr, raw)
                self._sending.append(key)
                self._counted.add(key)
            self.stats["mtp_frames"] = sum(1 for k in self._counted if k.startswith("mtp_kv/"))
        elif kind == "end":
            end = dict(item[1], kv_frames=self.stats.get("kv_frames", 0),
                       frames=self.stats.get("kv_frames", 0) + self.stats["gdn_frames"] + self.stats["mtp_frames"])
            self._send(sock, KIND_END, end)
            r = self._reply(sock, KIND_DONE, max(wait, 30.0))
            self.stats["done"] = r
            if r is not None and not r.get("ok", False):
                raise RuntimeError(f"receiver DONE not ok: missing {r.get('missing', [])[:8]}")
        elif kind == "error":
            self._send(sock, KIND_ERROR, item[1])
        else:
            raise ValueError(f"unknown export item {kind}")


# ---------------------------------------------------------------------------------------------------------------
# Payload builders (engine thread; references only, no copies)
# ---------------------------------------------------------------------------------------------------------------


def kv_frames(staged: list, n_layers: int, cards: int = 2, swap_cards: bool = False) -> list:
    """The TierBackend staged list [cache0 card0, cache0 card1, cache1 card0, ...] with caches flat [L0 K, L0 V, L1 K,
    ...] -> [(header, bytes)] in (layer, which, card) order."""
    if len(staged) != n_layers * 2 * cards:
        raise ValueError(f"{ENV}: staged block has {len(staged)} shards, want {n_layers * 2 * cards}")
    out = []
    for l in range(n_layers):
        for w, which in enumerate(("k", "v")):
            for c in range(cards):
                src = (cards - 1 - c) if swap_cards else c
                out.append(({"card": c, "layer": l, "which": which}, staged[(2 * l + w) * cards + src]))
    return out


def gdn_frames(snap: list, cards: int = 2, shift_layers: bool = False) -> list:
    """A prefix-cache GDN snapshot (per GDN layer: rec [cards, Nv, Dk, Dv], K conv rows each [cards, 1, D]; host torch)
    -> [(header, bytes)]: per card and layer, part 'rec' (the card's [Nv, Dk, Dv]) and part 'conv' ([K, D], the K
    rows in conv_states list order)."""
    import torch

    n = len(snap)
    out = []
    for c in range(cards):
        for l in range(n):
            rec, convs = snap[(l + 1) % n if shift_layers else l]
            r = rec[c].contiguous()
            cv = torch.stack([x[c, 0] for x in convs]).contiguous()
            out.append(({"card": c, "layer": l, "part": "rec", "dtype": str(r.dtype).replace("torch.", ""),
                         "shape": list(r.shape)}, r.view(torch.uint8).reshape(-1)))
            out.append(({"card": c, "layer": l, "part": "conv", "dtype": str(cv.dtype).replace("torch.", ""),
                         "shape": list(cv.shape)}, cv.view(torch.uint8).reshape(-1)))
    return out


def mtp_kv_frames(block: int, staged: list, cards: int = 2, swap_cards: bool = False) -> list:
    """One MTP KV block staged as [K card0, K card1, V card0, V card1] -> [(header, bytes)] in (which, card) order."""
    if len(staged) != 2 * cards:
        raise ValueError(f"{ENV}: staged MTP block has {len(staged)} shards, want {2 * cards}")
    out = []
    for w, which in enumerate(("k", "v")):
        for c in range(cards):
            src = (cards - 1 - c) if swap_cards else c
            out.append(({"block": int(block), "card": c, "which": which}, staged[w * cards + src]))
    return out


def mtp_block_map(origin: int, hit: int, n_tokens: int, prefix_tokens: int, bs: int = TT_BLOCK) -> list:
    """[(absolute block bi, page-table index)] of the MTP KV a warmed request holds: the MTP head writes absolute
    position p >= origin at relative index p - origin through the slot's page table shifted by hit // bs
    (mtp_batch_host.shifted_page_table), i.e. into page-table entry (p - origin) // bs + hit // bs. origin and hit are
    block-aligned (the warm span is on the N = 2048 grid). Blocks before max(origin, prefix_tokens) are not sent: the
    receiver holds the prefix itself, and TT never warmed positions below origin."""
    origin, hit, n, p = int(origin), int(hit), int(n_tokens), int(prefix_tokens)
    if origin % bs or hit % bs or hit > origin:
        raise ValueError(f"{ENV}: MTP span origin {origin} / hit {hit} not block-aligned or origin < hit")
    lo = max(origin, p) // bs
    return [(bi, bi - origin // bs + hit // bs) for bi in range(lo, -(-n // bs))]


class MTPStager:
    """Device -> host copies of the MTP draft layer's paged KV (mtp_batch.MTPBatch.kv: K, V, each [nb, nkv_local,
    bs, hd] per card, the same tile layout as the attention caches): the TierBackend slice program and per-card
    uint8 views of fixed host tensors. stage(b) returns fresh byte copies [K c0, K c1, V c0, V c1]."""

    def __init__(self, mesh, kv_pair, nkv: int, bs: int, hd: int, cards: int = 2):
        import torch
        import ttnn

        self.ttnn, self.torch, self.mesh = ttnn, torch, mesh
        self.caches = list(kv_pair)
        shp = tuple(int(x) for x in self.caches[0].shape)
        if shp[1:] != (nkv, bs, hd) or tuple(int(x) for x in self.caches[1].shape) != shp:
            raise RuntimeError(f"{ENV_MTP}: MTP KV shape {shp} is not [nb, {nkv}, {bs}, {hd}]")
        self.nb, self.nkv, self.bs, self.hd, self.cards = shp[0], nkv, bs, hd, cards
        shard = ttnn.ShardTensorToMesh(mesh, dim=1)
        rep = ttnn.ReplicateTensorToMesh(mesh)
        self._rep = rep
        z = torch.zeros(1, cards * nkv, bs, hd, dtype=torch.bfloat16)
        self.outs = [ttnn.from_torch(z, dtype=c.dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                                     memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=shard) for c in self.caches]
        self.hosts = [ttnn.from_device(o) for o in self.outs]
        self.views = []
        for h in self.hosts:
            hb = h.host_buffer()
            for col in range(cards):
                v = torch.from_dlpack(hb.get_shard(ttnn.MeshCoordinate(0, col)))
                if not v.is_contiguous():
                    raise RuntimeError(f"{ENV_MTP}: host shard view is not contiguous")
                self.views.append(v.view(-1).view(torch.uint8))
        z4 = torch.zeros(4, dtype=torch.int32)
        self.se = [ttnn.from_torch(z4, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=rep)
                   for _ in range(2)]
        self.dtypes = [c.dtype for c in self.caches]

    def _i32(self, vals):
        t = self.torch.tensor(vals, dtype=self.torch.int32)
        return self.ttnn.from_torch(t, dtype=self.ttnn.uint32, layout=self.ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep)

    def stage(self, b: int) -> list:
        ttnn = self.ttnn
        b = int(b)
        if not 0 <= b < self.nb:
            raise RuntimeError(f"{ENV_MTP}: MTP block {b} outside [0, {self.nb})")
        ttnn.copy_host_to_device_tensor(self._i32([b, 0, 0, 0]), self.se[0])
        ttnn.copy_host_to_device_tensor(self._i32([b + 1, self.nkv, self.bs, self.hd]), self.se[1])
        for c, o, h in zip(self.caches, self.outs, self.hosts):
            ttnn.slice(c, self.se[0], self.se[1], slice_dim=0, num_devices=self.nb, output_tensor=o)
            ttnn.copy_device_to_host_tensor(o, h, blocking=False)
        ttnn.synchronize_device(self.mesh)
        return [v.clone() for v in self.views]


def kv_formats(staged: list, nkv: int, bs: int, hd: int, cards: int = 2) -> tuple[str, str]:
    tiles = nkv * bs * hd // 1024

    def fmt(t):
        n = int(_as_mv(t).nbytes)
        if n % tiles or (n // tiles) not in TILE_BYTES:
            raise ValueError(f"{ENV}: a staged cache shard of {n} B is not a known tile format")
        return TILE_BYTES[n // tiles]

    return fmt(staged[0]), fmt(staged[cards])


# ---------------------------------------------------------------------------------------------------------------
# Engine side
# ---------------------------------------------------------------------------------------------------------------


class _Req:
    __slots__ = ("session", "cursor", "prefix_tokens", "n_tokens", "params", "finished", "mtp", "rid", "row")

    def __init__(self, session, prefix_tokens, n_tokens, params, mtp=False):
        self.session, self.prefix_tokens, self.n_tokens, self.params = session, prefix_tokens, n_tokens, params
        self.cursor = prefix_tokens // TT_BLOCK
        self.finished = False
        self.mtp = bool(mtp)
        self.rid, self.row = None, None  # the engine's request id and page-table row (MTP KV lookup at the final step)


def request_params(sampling_params) -> dict | None:
    """The request's export marker: kv_transfer_params {"pd_export": true | {"target", "req_id", "prefix_tokens"}}."""
    ea = getattr(sampling_params, "extra_args", None) or {}
    kt = ea.get("kv_transfer_params") or {}
    p = kt.get("pd_export") if isinstance(kt, dict) else None
    if not p:
        return None
    return dict(p) if isinstance(p, dict) else {}


def visual_positions(features) -> list[list]:
    """The native renderer's visual placeholder spans in sequence order."""
    return [[feature.modality, int(feature.mm_position.offset), int(feature.mm_position.length)]
            for feature in features or ()]


def visual_grids(features) -> list:
    """Record the renderer's T/H/W grids, including video temporal sampling."""
    return [feature.data[f"{feature.modality}_grid_thw"].data.tolist() for feature in features or ()]


def crop_visual_export(request):
    params = request_params(getattr(request, "sampling_params", None))
    if not params or params.get("visual_n1") is not True:
        return request
    ids = request.prompt_token_ids
    positions = visual_positions(request.mm_features)
    if (ids is None or len(ids) < 2 or not positions
            or any(kind not in ("image", "video") or offset < 0 or length < 1
                   or offset + length >= len(ids) for kind, offset, length in positions)):
        raise ValueError("Visual N-1 export needs a complete visual prefix followed by a text token")
    if request.sampling_params.max_tokens != 1 or params.get("prefix_tokens", 0) != 0:
        raise ValueError("Visual export needs a cold prefix and exactly one discarded output token")
    request.prompt_token_ids = ids[:-1]
    return request


class Exporter:
    """Runner-side half. ``backend`` is the S12P TierBackend (staging ring + slot bytes)."""

    def __init__(self, backend, model, n_gdn_layers: int = 48, model_name: str = "", sock_factory=None, runner=None):
        self.backend = backend
        self.runner = runner  # the model runner (its .requests), read by the MTP warm hook before an export starts
        self.mtp = None  # MTPStager (attach_mtp)
        self.mtp_warm = None  # the model's _MTPWarm (its pd_hook / pd_spans)
        self.mtp_flush = None  # the model's ph_flush_deferred (QWEN36_PREFILL_DEFER_FINISH parks the last warm finish)
        self.model = model  # the vLLM-facing wrapper (prefix_cache_snapshot / prefix_cache_restore)
        self.n_layers = len(backend.flat) // 2
        self.cards = 2
        self.nkv, self.bs, self.hd = backend.nkv, backend.bs, backend.hd
        if self.bs != TT_BLOCK:
            raise RuntimeError(f"{ENV}: the attention block is {self.bs}, wire format v1 needs {TT_BLOCK}")
        self.n_gdn_layers = n_gdn_layers
        self.model_name = model_name
        self.sock_factory = sock_factory
        self.default_target = os.environ.get(ENV_TARGET) or None
        self.allowed = allowed_targets()  # ENV_TARGET + ENV_ALLOW; a request naming any other target is not exported
        logger.info(
            f"QWEN36_PD_EXPORT_MAX_QUEUED_MB engaged: cap_mib={max_queued_bytes() / (1 << 20):g} "
            "scope=all-live-sessions (queued payload only; excludes pre-queue staging)"
        )
        self.live: list = []  # ExportSessions whose sender has not finished (ENV_MAX_SESSIONS)
        self.reqs: dict[str, _Req] = {}
        self.swap = mustfail()
        self.k_fmt = self.v_fmt = None
        self.stats = {"requests": 0, "refused": 0, "hook_errors": 0, "blocks": 0, "blocks_from_tier": 0, "blocks_restaged": 0, "gdn_s": 0.0,
                      "stage_s": 0.0, "mtp_requests": 0, "mtp_blocks": 0, "mtp_s": 0.0, "mtp_skipped": 0}
        backend.export_hook = True  # TierBackend records the attention blocks it stages (staged_attn)

    # ---- MTP KV (wire v1.1) ----
    def attach_mtp(self, stager, warm, flush=None) -> None:
        """QWEN36_PD_EXPORT_MTP: ship the MTP layer's KV to requests that ask for it. warm: the model's _MTPWarm (span,
        prefix path); its pd_hook makes the last warmed row of an export request pair h_{n-1} with the request's
        next_token, and its pd_spans says which positions it warmed (origin, hit)."""
        if warm is None or not getattr(warm, "span", 0):
            raise RuntimeError(f"{ENV_MTP} needs QWEN36_MTP_WARM_TAIL with QWEN36_MTP_WARM_TAIL_SPAN (the warm pass "
                               "writes the MTP KV this exports)")
        self.mtp, self.mtp_warm, self.mtp_flush = stager, warm, flush
        warm.pd_hook = self.mtp_hook

    def mtp_hook(self, req_id):
        """Called by the warm pass at a request's final step. None: not an MTP export; else the token paired with the
        last warmed row: the request's next_token (>= 0), or -1 (keep the prefill argmax)."""
        rq = getattr(self.runner, "requests", None) if self.runner is not None else None
        st = rq.get(req_id) if rq is not None else None
        p = request_params(st.sampling_params) if st is not None else None
        if not p or not p.get("mtp_kv"):
            return None
        nt = p.get("next_token")
        try:
            return self._int(nt, "next_token", 0) if nt is not None else -1
        except ValueError:
            return -1  # refused by _validate too: this request is not exported

    def _mtp_payload(self, r: "_Req", rid: str, row: list) -> tuple[list, dict]:
        """(frames, END fields) of request r's MTP KV after its final step."""
        if self.mtp_flush is not None:
            self.mtp_flush()  # QWEN36_PREFILL_DEFER_FINISH: run the parked warm finish (this step's last user) now
        span = self.mtp_warm.pd_spans.pop(rid, None) if self.mtp_warm is not None else None
        if span is None:
            self.stats["mtp_skipped"] += 1
            return [], {"mtp_kv_blocks": [], "mtp_kv_skipped": "the warm pass did not warm this request"}
        origin, hit, total, tok = span[:4]
        if int(total) != r.n_tokens:
            self.stats["mtp_skipped"] += 1
            return [], {"mtp_kv_blocks": [], "mtp_kv_skipped": f"warmed {total} tokens, exported {r.n_tokens}"}
        frames, blocks = [], []
        t0 = time.perf_counter()
        try:
            for bi, pti in mtp_block_map(origin, hit, r.n_tokens, r.prefix_tokens):
                phys = int(row[pti])
                frames += mtp_kv_frames(bi, self.mtp.stage(phys), self.cards, swap_cards=self.swap)
                blocks.append(bi)
        except Exception as e:  # noqa: BLE001 -- the attention KV is already on the wire: degrade to a v1 import
            self.stats["mtp_skipped"] += 1
            logger.warning(f"{ENV_MTP}: req={rid} MTP staging failed, exported without MTP KV: {type(e).__name__}: {e}")
            return [], {"mtp_kv_blocks": [], "mtp_kv_skipped": f"{type(e).__name__}: {e}"}
        dt = time.perf_counter() - t0
        self.stats["mtp_s"] += dt
        self.stats["mtp_blocks"] += len(blocks)
        return frames, {"mtp_kv_blocks": blocks, "mtp_kv_origin": int(origin), "mtp_kv_tt_hit": int(hit),
                        "mtp_kv_last_token": int(tok), "mtp_kv_stage_s": round(dt, 4)}

    # ---- request lifecycle ----
    def _refuse(self, req_id: str, why: str) -> None:
        self.stats["refused"] += 1
        logger.warning(f"{ENV}: req={req_id} not exported: {why}")

    @staticmethod
    def _int(v, name: str, lo: int | None = None) -> int:
        """A request-supplied integer: an int (or a decimal string), never a bool / float / other; lo: lower bound."""
        if isinstance(v, bool) or not isinstance(v, (int, str)):
            raise ValueError(f"{name}={v!r} is not an integer")
        try:
            x = int(v)
        except ValueError:
            raise ValueError(f"{name}={v!r} is not an integer") from None
        if lo is not None and x < lo:
            raise ValueError(f"{name}={x} < {lo}")
        return x

    def _validate(self, params: dict, n_prompt: int) -> tuple:
        """(target (host, port), prefix_tokens, next_token or None, export req_id) of a request's pd_export params;
        raises ValueError on anything malformed or not allowed. Request data never reaches the engine unchecked."""
        t = params.get("target") or self.default_target
        if not t:
            raise ValueError(f"no target and {ENV_TARGET} is unset")
        if not isinstance(t, str):
            raise ValueError(f"target {t!r} is not a string")
        target = parse_target(t)
        if self.sock_factory is None and target not in self.allowed:
            raise ValueError(f"target {t!r} is not allowed ({ENV_TARGET} / {ENV_ALLOW}: "
                             f"{sorted(f'{h}:{p}' for h, p in self.allowed) or 'none'})")
        prefix = self._int(params.get("prefix_tokens", 0) or 0, "prefix_tokens", 0)
        if prefix % TT_BLOCK or prefix > n_prompt:
            raise ValueError(f"prefix_tokens={prefix} is not a {TT_BLOCK} multiple <= the prompt ({n_prompt})")
        nt = params.get("next_token")
        nt = None if nt is None else self._int(nt, "next_token", 0)
        rid = params.get("req_id")
        if rid is not None and (not isinstance(rid, (str, int)) or isinstance(rid, bool) or len(str(rid)) > 256):
            raise ValueError(f"req_id {str(rid)[:40]!r} is not a string of <= 256 characters")
        return target, prefix, nt, rid

    def _start(self, req_id: str, req_state, params: dict) -> _Req | None:
        """Open the export of one request, or refuse it (logged; the request is served normally, without export).
        Never raises."""
        try:
            prompt = list(req_state.prompt_token_ids)
            target, prefix, next_token, rid = self._validate(params, len(prompt))
            visual = ((visual_positions(req_state.mm_features), visual_grids(req_state.mm_features))
                      if params.get("visual_n1") is True and os.environ.get(ENV_VISUAL) == "1" else None)
            if visual is not None and params.get("mtp_kv"):
                raise ValueError("visual export does not ship MTP KV (RoPE convention of media MTP rows unverified)")
            if visual is None and getattr(req_state, "mm_features", None):
                # Without the visual export the manifest carries token ids only: the RTX would decode identical
                # <|image_pad|> runs with 1D positions (and could prefix-match two different images). Serve locally.
                raise ValueError("media request without the visual export (QWEN36_PD_VISUAL_EXPORT + visual_n1)")
        except Exception as e:  # noqa: BLE001 - a bad request never reaches the engine
            self._refuse(req_id, f"{type(e).__name__}: {e}")
            return None
        self.live = [x for x in self.live if not x.done.is_set()]
        try:
            cap = int(os.environ.get(ENV_MAX_SESSIONS, "16"))
        except ValueError:
            cap = 16
        if cap > 0 and len(self.live) >= cap:
            self._refuse(req_id, f"{len(self.live)} live export sessions ({ENV_MAX_SESSIONS}={cap})")
            return None
        sess = ExportSession(str(rid or req_id), target, release=self._release, sock_factory=self.sock_factory,
                             pins=self._pins_held)
        self.live.append(sess)
        mtp = bool(params.get("mtp_kv")) and self.mtp is not None
        if params.get("mtp_kv") and self.mtp is None:
            logger.warning(f"{ENV}: req={req_id} asked for mtp_kv but {ENV_MTP} is off; exporting without it")
        r = _Req(sess, prefix, len(prompt), params, mtp=mtp)
        self.reqs[req_id] = r
        self.stats["requests"] += 1
        self.stats["mtp_requests"] += int(mtp)
        manifest = self._manifest(sess.req_id, prompt, prefix, mtp=mtp, next_token=next_token)
        if visual is not None:
            manifest.update(visual_n1=True, visual_positions=visual[0], visual_grids=visual[1])
        sess.put(("manifest", manifest))
        return r

    def _manifest(self, req_id, prompt, prefix, mtp=False, next_token=None) -> dict:
        n = len(prompt)
        m = {
            "v": WIRE_VERSION, "wire_minor": WIRE_MINOR, "req_id": req_id, "model": self.model_name, "token_ids": prompt, "n_tokens": n,
            "prefix_tokens": prefix, "tt_block": TT_BLOCK, "cards": self.cards,
            "blocks": list(range(prefix // TT_BLOCK, -(-n // TT_BLOCK))),
            "kv": {"layers": self.n_layers, "nkv_per_card": self.nkv, "head_dim": self.hd,
                   "k_fmt": self.k_fmt or "bfp8_b", "v_fmt": self.v_fmt or "bfp4_b",
                   "layer_index": "attention ordinal (model layer 4*l+3)",
                   "valid_tokens_last_block": n - (-(-n // TT_BLOCK) - 1) * TT_BLOCK if n else 0},
            "gdn": {"layers": self.n_gdn_layers, "state_dtype": "bf16", "conv_rows": 4, "state_pos": n,
                    "rec_per_card": "[Nv_local=24, Dk=128, Dv=128]", "conv_per_card": "[4, qkv_dim_tp=5120]"},
            "mtp_tail": None, "layout_version": LAYOUT_VERSION, "hash": "xxh64",
            "mustfail": bool(self.swap),
        }
        if mtp:
            m["mtp_kv"] = {"layers": 1, "nkv_per_card": self.nkv, "head_dim": self.hd,
                           "k_fmt": self.k_fmt or "bfp8_b", "v_fmt": self.v_fmt or "bfp4_b",
                           "convention": "row p = MTP layer K/V of (h_p, tok_{p+1}), RoPE at absolute p",
                           "next_token": None if next_token is None else int(next_token),
                           "blocks": [], "blocks_from": "END.mtp_kv_blocks"}  # the warm span decides; END lists them
        return m

    def _pins_held(self) -> int:
        """Tier slots pinned by export senders right now (0 when no export is in flight)."""
        pins = getattr(self.backend, "_export_pins", None)
        return len(pins) if pins is not None else len(getattr(self.backend, "pins", {}))

    def _release(self, item):
        if item and item[0] == "kv" and len(item) > 3 and item[3] is not None:
            self.backend.export_unpin(item[3])

    def finished(self, req_id: str) -> None:
        """The scheduler finished (or aborted) the request: close a session that never reached its final step."""
        r = self.reqs.pop(req_id, None)
        if r is not None and not r.finished:
            r.session.put(("error", {"error": "request finished before its final prefill step", "blocks": r.cursor}))

    # ---- the per-step hook ----
    def export_row_slots(self, runner, model_input, slots) -> set:
        """QWEN36_PD_EXPORT_CKPT_ROWS: the decode slots of this step's export-marked rows (an export already started,
        or a request whose kv_transfer_params carry pd_export), i.e. the rows whose final GDN checkpoint after_prefill
        may ship in this step. Read-only: starts nothing."""
        out = set()
        for i, rid in enumerate(model_input.row_req_ids or []):
            if i >= len(slots):
                break
            if rid in self.reqs:
                out.add(slots[i])
                continue
            st = runner.requests.get(rid)
            if st is not None and request_params(st.sampling_params) is not None:
                out.add(slots[i])
        return out

    def after_prefill(self, runner, model_input, slots, plans, snapshots_by_slot: dict) -> None:
        """Called on the engine thread after a prefill forward and the host tier's stores for this step. Never raises:
        an unexpected error fails this step's exports (each session gets ERROR, every pin taken here is released) and
        is logged; the step and every other user are unaffected."""
        self._step_pins: list = []
        self._step_reqs: list = []
        try:
            self._after_prefill(runner, model_input, slots, plans, snapshots_by_slot)
        except Exception as e:  # noqa: BLE001 - an export never takes down the engine
            self.stats["hook_errors"] += 1
            logger.warning(f"{ENV}: export step failed, its exports aborted: {type(e).__name__}: {e}")
            for pin in self._step_pins:
                try:
                    self.backend.export_unpin(pin)
                except Exception:  # noqa: BLE001
                    pass
            for rid, r in self._step_reqs:
                if not r.finished:
                    r.finished = True
                    r.session.put(("error", {"error": f"export step failed: {type(e).__name__}: {e}"}))
                self.reqs.pop(rid, None)
            try:
                self.backend.staged_attn.clear()
            except Exception:  # noqa: BLE001
                pass
        finally:
            self._step_pins, self._step_reqs = [], []

    def _drop_step_pin(self, pin) -> None:
        """Drop exactly this pin object from the step's unpin list. By identity, not list.remove's ==: two pins whose
        lists compare equal (same slot contents) must not hand one pin's ownership to the other, or the error path
        unpins a pin the session already owns and leaks the one it should have released."""
        for k, q in enumerate(self._step_pins):
            if q is pin:
                del self._step_pins[k]
                return

    def _after_prefill(self, runner, model_input, slots, plans, snapshots_by_slot: dict) -> None:
        ids = model_input.row_req_ids
        if not ids:
            return
        work = []
        for i, rid in enumerate(ids):
            r = self.reqs.get(rid)
            if r is None:
                st = runner.requests.get(rid)
                p = request_params(st.sampling_params) if st is not None else None
                if p is None:
                    continue
                r = self._start(rid, st, p)
                if r is None:
                    continue
            work.append((i, rid, r))
            self._step_reqs.append((rid, r))
        if not work:
            self.backend.staged_attn.clear()
            return
        t0 = time.perf_counter()
        staged = self.backend.staged_attn
        tables = model_input.block_tables_per_group[runner._qwen_attention_group]
        pending = []
        for i, rid, r in work:
            try:
                end = int(model_input.prompt_lens[i])
                final = bool(plans[i].final) if plans else end >= r.n_tokens
                done = -(-end // TT_BLOCK) if final else end // TT_BLOCK
                row = tables[i].tolist()
                for bi in range(r.cursor, done):
                    b = int(row[bi])
                    lst = staged.get(b)
                    if lst is not None:
                        self.backend.export_pin(lst)
                        self._step_pins.append(lst)
                        self.stats["blocks_from_tier"] += 1
                        pending.append((r, bi, lst, lst))
                    else:
                        lst = self.backend.store_block(b, None, sync=False)
                        self.stats["blocks_restaged"] += 1
                        pending.append((r, bi, lst, None))
                r.cursor = max(r.cursor, done)
                if final:
                    r.rid, r.row = rid, row
                    pending.append((r, "final", slots[i], None))
            except Exception as e:  # noqa: BLE001 - an export problem never fails the step
                logger.warning(f"{ENV}: req={rid} export aborted: {type(e).__name__}: {e}")
                r.session.put(("error", {"error": f"{type(e).__name__}: {e}"}))
                r.finished = True
        staged.clear()
        if any(p[1] != "final" for p in pending):
            self.backend.drain()  # the staged D2Hs and their copy-out into the slot bytes are complete
        self.stats["stage_s"] += time.perf_counter() - t0
        for r, bi, x, pin in pending:
            if pin is not None:
                self._drop_step_pin(pin)  # from here on the session's release (or the unpin below) owns it
            if r.finished and bi != "final":  # aborted above: just release
                if pin is not None:
                    self.backend.export_unpin(pin)
                continue
            try:
                if bi == "final":
                    t1 = time.perf_counter()
                    snap = snapshots_by_slot.get(x)
                    if snap is None:
                        # our own snapshot: under CKPT_DEFER it is staged, and nobody else holds the StagedRef, so
                        # resolving (and releasing its pool entry) here is safe
                        snap = self.model.prefix_cache_snapshot([x])[0]
                        snap = resolve_staged(self.model, snap)
                    elif type(snap).__name__ == "StagedRef":
                        # the runner's snapshot: a StagedRef there is still referenced by its deferred list
                        # (_ckpt_deferred) -- resolving it here would release a pool entry the runner reads at the
                        # next step. Unreachable: QWEN36_PD_EXPORT_CKPT_ROWS resolves export rows in-step before this
                        # hook. Fail this export closed rather than corrupt the pool.
                        raise RuntimeError(f"{ENV}: slot {x} final checkpoint is still staged by the runner; export "
                                           f"rows must be resolved in-step ({ENV_CKPT_ROWS})")
                    self.stats["gdn_s"] += time.perf_counter() - t1
                    end = {"blocks": r.cursor - r.prefix_tokens // TT_BLOCK, "ok": True}
                    if r.mtp:
                        mframes, mend = self._mtp_payload(r, r.rid, r.row)
                        if mframes:
                            r.session.put(("mtp", mframes))
                        end.update(mend)
                    r.session.put(("gdn", gdn_frames(snap, self.cards, shift_layers=self.swap)))
                    r.session.put(("end", end))
                    r.finished = True
                else:
                    if self.k_fmt is None:
                        self.k_fmt, self.v_fmt = kv_formats(x, self.nkv, self.bs, self.hd, self.cards)
                    r.session.put(("kv", bi, kv_frames(x, self.n_layers, self.cards, swap_cards=self.swap), pin))
                    self.stats["blocks"] += 1
            except Exception as e:  # noqa: BLE001
                logger.warning(f"{ENV}: req={r.session.req_id} export aborted: {type(e).__name__}: {e}")
                if pin is not None:
                    self.backend.export_unpin(pin)
                r.session.put(("error", {"error": f"{type(e).__name__}: {e}"}))
                r.finished = True
        for _, rid, r in work:
            if r.finished:
                self.reqs.pop(rid, None)
        now = time.monotonic()
        if now - getattr(self, "_last_log", 0.0) >= 60.0:
            self._last_log = now
            logger.info(f"{ENV} stats: {({k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.stats.items()})}")

    # ---- boot self-test ----
    def selftest(self) -> dict:
        """Export a pattern block and a pattern live GDN state through the served path to a loopback receiver; decode
        and compare exactly; the wrong-input branch (a second pattern, a card-swapped decode, a layer-shifted state)
        must differ. Raises (refusing the boot) on any miss."""
        import numpy as np
        import torch
        import ttnn

        be = self.backend
        t0 = time.perf_counter()
        a, b = be.nvb - 1, be.nvb - 2
        g = torch.Generator().manual_seed(20261031)
        ref_vals: dict[int, list] = {}

        def fill(block, seed):  # the TierBackend.selftest construction; returns ttnn's own decode of each cache
            g.manual_seed(seed)
            ttnn.copy_host_to_device_tensor(be._host_i32([block], shape=(1, 1)), be.pt)
            vals = []
            for c in be.flat:
                x = torch.randn(1, 2 * be.nkv, be.bs, be.hd, generator=g).to(torch.bfloat16)
                h = ttnn.from_torch(x, dtype=c.dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=be._shard)
                ttnn.copy_host_to_device_tensor(h, be.staging[c.dtype])
                ttnn.experimental.paged_fill_cache(c, be.staging[c.dtype], be.pt, batch_idx=0)
                comp = ttnn.ConcatMeshToTensor(be.mesh, dim=1)
                vals.append(ttnn.to_torch(h, mesh_composer=comp).float().reshape(2 * be.nkv, be.bs, be.hd)
                            .permute(1, 0, 2).contiguous().numpy())
            ttnn.synchronize_device(be.mesh)
            return vals

        ref_vals[a] = fill(a, 11)
        ref_vals[b] = fill(b, 12)
        # GDN: a pattern written into decode slot 0 through the restore path, read back by the served snapshot path.
        slot = 0
        before = self.model.prefix_cache_snapshot([slot])[0]
        pat = [(torch.randn(r.shape, generator=g).to(r.dtype), [torch.randn(c.shape, generator=g).to(c.dtype)
                                                                for c in cs]) for r, cs in before]
        self.model.prefix_cache_restore([slot], [pat])
        try:
            frames = self._loopback([a, b], slot)
        finally:
            self.model.prefix_cache_restore([slot], [before])
        kinds = [k for k, _, _ in frames]
        man = frames[0][1]
        kv = {}
        for k, h, raw in frames:
            if k == KIND_KV_BLOCK:
                kv[(h["block"], h["layer"], h["which"], h["card"])] = raw
        fmts = {"k": man["kv"]["k_fmt"], "v": man["kv"]["v_fmt"]}

        def decode(block_idx, l, which, swap=False):
            cards = [kv[(block_idx, l, which, c)] for c in range(self.cards)]
            if swap:
                cards = cards[::-1]
            return tt_block_to_tokens([_words(x) for x in cards], fmts[which], be.nkv, be.bs, be.hd)

        kv_exact = all(np.array_equal(decode(bi, l, w), ref_vals[blk][2 * l + (w == "v")])
                       for bi, blk in ((0, a), (1, b)) for l in range(self.n_layers) for w in ("k", "v"))
        kv_differs = any(not np.array_equal(decode(1, l, w), ref_vals[a][2 * l + (w == "v")])
                         for l in range(self.n_layers) for w in ("k", "v"))
        swap_refused = not np.array_equal(decode(0, 0, "k", swap=True), ref_vals[a][0])
        gdn = {(h["card"], h["layer"], h["part"]): (h, raw) for k, h, raw in frames if k == KIND_GDN_STATE}

        def gdn_bytes(c, l, part, src):
            rec, convs = src[l]
            t = rec[c] if part == "rec" else torch.stack([x[c, 0] for x in convs])
            return t.contiguous().view(torch.uint8).numpy().tobytes()

        gdn_exact = len(gdn) == 2 * self.cards * len(pat) and all(
            bytes(gdn[(c, l, p)][1]) == gdn_bytes(c, l, p, pat)
            for c in range(self.cards) for l in range(len(pat)) for p in ("rec", "conv"))
        shifted = [pat[(l + 1) % len(pat)] for l in range(len(pat))]
        gdn_differs = any(bytes(gdn[(0, l, "rec")][1]) != gdn_bytes(0, l, "rec", shifted) for l in range(len(pat)))
        res = {"kv_exact": kv_exact, "kv_mustdiffer_differs": kv_differs, "card_swap_refused": swap_refused,
               "gdn_exact": gdn_exact, "gdn_mustdiffer_differs": gdn_differs, "frames": len(frames),
               "kinds": sorted(set(kinds)), "k_fmt": fmts["k"], "v_fmt": fmts["v"], "blocks": [a, b],
               "hash": _load_xxh()[0], "mustfail": self.swap, "s": round(time.perf_counter() - t0, 3)}
        ok = (kv_exact and kv_differs and swap_refused and gdn_exact and gdn_differs
              and kinds[0] == KIND_MANIFEST and kinds[-1] == KIND_END)
        if not ok:
            raise RuntimeError(f"{ENV} self-test REFUSED: {res}")
        return res

    def selftest_mtp(self) -> dict:
        """QWEN36_PD_EXPORT_MTP boot self-test (refuses the boot on any miss): pattern blocks written into the MTP
        layer's paged K/V (paged_fill_cache, the served cast) are staged by MTPStager and framed by mtp_kv_frames; the
        frames must decode (the vendored pdsplit unpack) to exactly ttnn's own values of the pattern, a second pattern
        and a card-swapped decode must DIFFER. Under QWEN36_PD_EXPORT_MUSTFAIL the frames are card-swapped: REFUSED.
        Leaves pattern bytes in two MTP blocks no request holds yet (the warm pass / decode overwrite before any read)."""
        import numpy as np
        import torch
        import ttnn

        be, st = self.backend, self.mtp
        t0 = time.perf_counter()
        a, b = be.nvb - 1, be.nvb - 2
        g = torch.Generator()
        truth = {}
        for blk, seed in ((a, 21), (b, 22)):
            g.manual_seed(seed)
            ttnn.copy_host_to_device_tensor(be._host_i32([blk], shape=(1, 1)), be.pt)
            vals = []
            for c in st.caches:
                x = torch.randn(1, 2 * be.nkv, be.bs, be.hd, generator=g).to(torch.bfloat16)
                h = ttnn.from_torch(x, dtype=c.dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=be._shard)
                ttnn.copy_host_to_device_tensor(h, be.staging[c.dtype])
                ttnn.experimental.paged_fill_cache(c, be.staging[c.dtype], be.pt, batch_idx=0)
                comp = ttnn.ConcatMeshToTensor(be.mesh, dim=1)
                vals.append(ttnn.to_torch(h, mesh_composer=comp).float().reshape(2 * be.nkv, be.bs, be.hd)
                            .permute(1, 0, 2).contiguous().numpy())
            ttnn.synchronize_device(be.mesh)
            truth[blk] = vals
        fr = {blk: {(h["which"], h["card"]): raw for h, raw in mtp_kv_frames(i, st.stage(blk), self.cards,
                                                                             swap_cards=self.swap)}
              for i, blk in enumerate((a, b))}
        fmts = {"k": self.k_fmt or "bfp8_b", "v": self.v_fmt or "bfp4_b"}

        def dec(blk, which, swap=False):
            cards = [_words(_as_mv(fr[blk][(which, c)])) for c in range(self.cards)]
            return tt_block_to_tokens(cards[::-1] if swap else cards, fmts[which], be.nkv, be.bs, be.hd)

        exact = all(np.array_equal(dec(blk, w), truth[blk][wi]) for blk in (a, b) for wi, w in enumerate("kv"))
        differs = not np.array_equal(dec(b, "k"), truth[a][0])
        swap_refused = not np.array_equal(dec(a, "k", swap=True), truth[a][0])
        res = {"mtp_exact": exact, "mtp_mustdiffer_differs": differs, "mtp_card_swap_refused": swap_refused,
               "mtp_blocks": [a, b], "mtp_nb": st.nb, "mtp_dtypes": [str(d) for d in st.dtypes],
               "mustfail": self.swap, "s": round(time.perf_counter() - t0, 3)}
        if not (exact and differs and swap_refused):
            raise RuntimeError(f"{ENV_MTP} self-test REFUSED: {res}")
        return res

    def _loopback(self, blocks: list, slot: int) -> list:
        """Run the served engine-side path for a synthetic request over device blocks `blocks` and decode slot `slot`
        into an in-process TCP receiver; returns the received frames (hashes verified)."""
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        got: list = []
        err: list = []

        def recv():
            try:
                conn, _ = srv.accept()
                with conn:
                    for k, h, raw in read_frames(conn, verify=True, reply=conn):
                        got.append((k, h, bytes(raw) if raw is not None else None))
            except Exception as e:  # noqa: BLE001
                err.append(e)

        th = threading.Thread(target=recv, daemon=True)
        th.start()
        n = len(blocks) * TT_BLOCK
        staged = [self.backend.store_block(b, None, sync=False) for b in blocks]
        self.backend.drain()
        self.k_fmt, self.v_fmt = kv_formats(staged[0], self.nkv, self.bs, self.hd, self.cards)
        sess = ExportSession("selftest", ("127.0.0.1", srv.getsockname()[1]), release=self._release)
        sess.put(("manifest", self._manifest("selftest", [0] * n, 0)))
        for bi, lst in enumerate(staged):
            sess.put(("kv", bi, kv_frames(lst, self.n_layers, self.cards, swap_cards=self.swap), None))
        snap = self.model.prefix_cache_snapshot([slot])[0]
        sess.put(("gdn", gdn_frames(snap, self.cards, shift_layers=self.swap)))
        sess.put(("end", {"blocks": len(blocks), "ok": True}))
        sess.done.wait(120)
        th.join(120)
        srv.close()
        if err or sess.failed:
            raise RuntimeError(f"{ENV} self-test REFUSED: loopback failed: {err or sess.failed}")
        return got
