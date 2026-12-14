"""P/D handoff wire format v1 (docs/PD-BUILD-CONTRACT.md is the authority).

One TCP stream per request, little-endian, length-prefixed frames: ``u32 kind | u64 len | payload``.

Sender -> receiver (contract v1):
  1 MANIFEST   JSON
  2 KV_BLOCK   JSON header + b"\\n" + raw TT packed tile stream (one block, one cache, one card)
  3 GDN_STATE  JSON header + b"\\n" + raw bf16 (TT per-card layout)
  4 MTP_TAIL   JSON header + b"\\n" + raw bf16 [T, hidden]
  5 END        JSON {"blocks": n_tt_blocks, "kv_frames": n_kv_frames, "frames": n_data_frames, "ok": true}
               (``blocks`` = count of distinct 2048-token TT blocks sent, as stream C's producer writes it)
  6 ERROR      JSON {"error": "..."} (either direction)
Receiver -> sender (stream B additions, same framing; a v1 sender must read them):
  7 RESUME     JSON {"req_id", "have": [frame keys]} -- reply to every MANIFEST; the sender skips frames in "have"
  8 DONE       JSON {"req_id", "ok": bool, "missing": [frame keys]} -- reply to END
v1.1 (round 3, additive; the MANIFEST says "wire_minor": 1 and carries "mtp_kv" only when the request asked for it, so a
v1 receiver never sees the new kind):
  9 MTP_KV     JSON header {"block", "card", "which": "k"|"v", "xxh64"} + b"\n" + raw TT packed tile stream of one block
               of the MTP draft layer's KV on one card (same layout as KV_BLOCK). Row p of block b is position
               b*tt_block + p in vLLM's drafter convention: the MTP layer's K/V of (h_p, tok_{p+1}), RoPE at p.
               The blocks sent are listed in END "mtp_kv_blocks" (TT may warm fewer than requested).

``xxh64`` in a data-frame header is the lowercase 16-hex-digit XXH64 (seed 0) of the raw bytes after the newline.
A frame key identifies a data frame for resume: ``kv/<block>/<card>/<layer>/<k|v>``, ``gdn/<card>/<layer>/<rec|conv>``,
``mtp``, ``mtp_kv/<block>/<card>/<k|v>``.
"""

from __future__ import annotations

import json
import socket
import struct

import xxhash

MANIFEST, KV_BLOCK, GDN_STATE, MTP_TAIL, END, ERROR, RESUME, DONE, MTP_KV = 1, 2, 3, 4, 5, 6, 7, 8, 9
KIND_NAMES = {MANIFEST: "MANIFEST", KV_BLOCK: "KV_BLOCK", GDN_STATE: "GDN_STATE", MTP_TAIL: "MTP_TAIL", END: "END",
              ERROR: "ERROR", RESUME: "RESUME", DONE: "DONE", MTP_KV: "MTP_KV"}
DATA_KINDS = (KV_BLOCK, GDN_STATE, MTP_TAIL, MTP_KV)
HDR = struct.Struct("<IQ")  # kind, payload length
MAX_JSON = 1 << 20  # a manifest with 1M token ids is ~7 MB; control frames above this are refused
MAX_JSON_MANIFEST = 64 << 20


class WireError(Exception):
    pass


def xxh64_hex(buf) -> str:
    return xxhash.xxh64(buf).hexdigest()


def frame_key(kind: int, h: dict) -> str:
    if kind == KV_BLOCK:
        return f"kv/{int(h['block'])}/{int(h['card'])}/{int(h['layer'])}/{h['which']}"
    if kind == GDN_STATE:
        return f"gdn/{int(h['card'])}/{int(h['layer'])}/{h['part']}"
    if kind == MTP_TAIL:
        return "mtp"
    if kind == MTP_KV:
        return f"mtp_kv/{int(h['block'])}/{int(h['card'])}/{h['which']}"
    raise WireError(f"kind {kind} has no frame key")


def mtp_kv_blocks(manifest: dict, end: dict | None = None) -> list[int]:
    """v1.1: the MTP_KV blocks a complete handoff carries: END "mtp_kv_blocks" once END is known, else the manifest's
    announced list (``mtp_kv.blocks``, may be absent); [] when the manifest has no "mtp_kv"."""
    if not manifest.get("mtp_kv"):
        return []
    if end is not None and "mtp_kv_blocks" in end:
        return [int(b) for b in end["mtp_kv_blocks"]]
    return [int(b) for b in (manifest["mtp_kv"].get("blocks") or [])]


def expected_keys(manifest: dict, end: dict | None = None) -> set[str]:
    """Every data-frame key a complete handoff for ``manifest`` carries.

    KV blocks are absolute TT block ids b (tokens [b*tt_block, (b+1)*tt_block)) covering
    [prefix_tokens, n_tokens); the GDN state is per card and layer; the MTP tail is present iff manifest["mtp_tail"];
    v1.1 MTP_KV frames for every card x {k, v} of the blocks in END "mtp_kv_blocks" (``end``, when known)."""
    keys = set()
    bs = int(manifest["tt_block"])
    n, p = int(manifest["n_tokens"]), int(manifest.get("prefix_tokens", 0))
    cards = int(manifest["cards"])
    kv, gdn = manifest.get("kv"), manifest.get("gdn")
    if kv and n > p:
        for b in range(p // bs, -(-n // bs)):
            for c in range(cards):
                for l in range(int(kv["layers"])):
                    for w in ("k", "v"):
                        keys.add(f"kv/{b}/{c}/{l}/{w}")
    if gdn:
        for c in range(cards):
            for l in range(int(gdn["layers"])):
                for part in ("rec", "conv"):
                    keys.add(f"gdn/{c}/{l}/{part}")
    if manifest.get("mtp_tail"):
        keys.add("mtp")
    for b in mtp_kv_blocks(manifest, end):
        for c in range(cards):
            for w in ("k", "v"):
                keys.add(f"mtp_kv/{b}/{c}/{w}")
    return keys


# ---------------------------------------------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------------------------------------------


def encode_json_frame(kind: int, obj: dict) -> bytes:
    p = json.dumps(obj, separators=(",", ":")).encode()
    return HDR.pack(kind, len(p)) + p


def data_frame_parts(kind: int, header: dict, raw) -> list:
    """[frame header + JSON header line, raw] for sendmsg; ``header`` gets its xxh64 filled in if missing."""
    mv = memoryview(raw).cast("B")
    if "xxh64" not in header:
        header = dict(header, xxh64=xxh64_hex(mv))
    hj = json.dumps(header, separators=(",", ":")).encode() + b"\n"
    return [HDR.pack(kind, len(hj) + mv.nbytes) + hj, mv]


def sendall_parts(sock: socket.socket, parts: list) -> None:
    """sendmsg with partial-write handling (no concatenation copy of large buffers)."""
    views = [memoryview(p).cast("B") for p in parts if len(p)]
    while views:
        n = sock.sendmsg(views[:64])
        while n:
            if n >= views[0].nbytes:
                n -= views[0].nbytes
                views.pop(0)
            else:
                views[0] = views[0][n:]
                n = 0


# ---------------------------------------------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------------------------------------------


def recv_exact_into(sock: socket.socket, mv: memoryview) -> None:
    got, n = 0, mv.nbytes
    while got < n:
        r = sock.recv_into(mv[got:], min(n - got, 8 << 20))
        if r == 0:
            raise ConnectionError("peer closed mid-frame")
        got += r


def recv_exact(sock: socket.socket, n: int) -> bytes:
    b = bytearray(n)
    recv_exact_into(sock, memoryview(b))
    return bytes(b)


def recv_frame_header(sock: socket.socket) -> tuple[int, int] | None:
    """(kind, len), or None on a clean EOF at a frame boundary."""
    b = bytearray(HDR.size)
    mv = memoryview(b)
    got = 0
    while got < HDR.size:
        r = sock.recv_into(mv[got:])
        if r == 0:
            if got == 0:
                return None
            raise ConnectionError("peer closed inside a frame header")
        got += r
    return HDR.unpack(b)


def recv_json(sock: socket.socket, n: int, kind: int) -> dict:
    lim = MAX_JSON_MANIFEST if kind == MANIFEST else MAX_JSON
    if n > lim:
        raise WireError(f"{KIND_NAMES.get(kind, kind)} JSON of {n} B exceeds {lim}")
    return json.loads(recv_exact(sock, n))


def recv_data_header(sock: socket.socket, n: int) -> tuple[dict, bytes, int]:
    """Read the JSON header line of a data frame.

    Returns (header, raw bytes already read past the newline, header line length including the newline)."""
    buf = bytearray()
    while True:
        want = min(512, n - len(buf))
        if want <= 0:
            raise WireError("data frame without a header newline")
        chunk = sock.recv(want)
        if not chunk:
            raise ConnectionError("peer closed inside a data header")
        i = chunk.find(b"\n")
        if i >= 0:
            buf += chunk[: i + 1]
            return json.loads(bytes(buf[:-1])), chunk[i + 1:], len(buf)
        buf += chunk
        if len(buf) > 65536:
            raise WireError("data header too long")


def read_stream(f) -> tuple[dict, list[tuple[int, dict, bytes]]]:
    """Parse a recorded wire stream (a file object): (manifest, [(kind, header, raw), ...]). Hashes are verified.

    This is the format stream C's fixtures use: the exact bytes a sender puts on the socket, MANIFEST first, END last.
    Receiver->sender frames (RESUME, DONE) never appear in a recording."""
    m, frames, _ = read_stream_end(f)
    return m, frames


def read_stream_end(f) -> tuple[dict, list[tuple[int, dict, bytes]], dict | None]:
    """read_stream plus the END object (None if the recording has no END)."""
    manifest, frames, end = None, [], None
    while True:
        hb = f.read(HDR.size)
        if not hb:
            break
        if len(hb) != HDR.size:
            raise WireError("truncated frame header")
        kind, n = HDR.unpack(hb)
        payload = f.read(n)
        if len(payload) != n:
            raise WireError("truncated frame")
        if kind == MANIFEST:
            manifest = json.loads(payload)
        elif kind in DATA_KINDS:
            i = payload.index(b"\n")
            h = json.loads(payload[:i])
            raw = payload[i + 1:]
            if xxh64_hex(raw) != h["xxh64"]:
                raise WireError(f"xxh64 mismatch in {frame_key(kind, h)}")
            frames.append((kind, h, raw))
        elif kind == END:
            end = json.loads(payload)
            break
        elif kind == ERROR:
            raise WireError(f"stream carries ERROR: {payload[:200]!r}")
    if manifest is None:
        raise WireError("stream has no MANIFEST")
    return manifest, frames, end


def write_stream(f, manifest: dict, frames) -> int:
    """Record a stream (the inverse of read_stream). ``frames``: iterable of (kind, header, raw). Returns bytes."""
    n = 0
    b = encode_json_frame(MANIFEST, manifest)
    f.write(b)
    n += len(b)
    cnt = kv = 0
    blocks: set[int] = set()
    mtp_blocks: set[int] = set()
    for kind, h, raw in frames:
        for part in data_frame_parts(kind, h, raw):
            f.write(part)
            n += len(part)
        cnt += 1
        if kind == KV_BLOCK:
            kv += 1
            blocks.add(int(h["block"]))
        elif kind == MTP_KV:
            mtp_blocks.add(int(h["block"]))
    end = {"blocks": len(blocks), "kv_frames": kv, "frames": cnt, "ok": True}
    if manifest.get("mtp_kv"):
        end["mtp_kv_blocks"] = sorted(mtp_blocks)
    b = encode_json_frame(END, end)
    f.write(b)
    return n + len(b)
