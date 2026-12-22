import io
import socket
import threading

import pytest

import wire
from ring import Arena
from receiver import Receiver
from sender import Sender


def _manifest(**over):
    m = {
        "v": 1,
        "wire_minor": 1,
        "req_id": "req-1",
        "model": "test-model",
        "token_ids": [1, 2, 3, 4],
        "n_tokens": 4,
        "prefix_tokens": 0,
        "tt_block": 2048,
        "cards": 2,
        "kv": {"layers": 1, "nkv_per_card": 1, "head_dim": 256, "k_fmt": "bfp8_b", "v_fmt": "bfp4_b"},
        "gdn": {"layers": 1, "state_dtype": "bf16", "conv_rows": 4, "state_pos": 4},
        "mtp_tail": None,
        "layout_version": 1,
        "hash": "xxh64",
    }
    m.update(over)
    return m


def _frames(manifest):
    out = []
    for card in range(manifest["cards"]):
        for which in ("k", "v"):
            out.append((wire.KV_BLOCK, {"block": 0, "card": card, "layer": 0, "which": which},
                        b"kv-" + bytes([card]) + which.encode()))
        for part in ("rec", "conv"):
            out.append((wire.GDN_STATE, {"card": card, "layer": 0, "part": part},
                        b"gdn-" + bytes([card]) + part.encode()))
    if manifest.get("mtp_kv"):
        for card in range(manifest["cards"]):
            for which in ("k", "v"):
                out.append((wire.MTP_KV, {"block": 0, "card": card, "which": which},
                            b"mtp-" + bytes([card]) + which.encode()))
    return out


def test_empty_xxh64_known_vector():
    assert wire.xxh64_hex(b"") == "ef46db3751d8e999"


def test_stream_roundtrip_and_expected_keys():
    m = _manifest(mtp_kv={"layers": 1, "nkv_per_card": 1, "head_dim": 256,
                          "k_fmt": "bfp8_b", "v_fmt": "bfp4_b", "blocks": []})
    frames = _frames(m)
    buf = io.BytesIO()
    wire.write_stream(buf, m, frames)
    buf.seek(0)
    got_m, got_frames, end = wire.read_stream_end(buf)
    assert got_m == m
    assert end["ok"] is True and end["blocks"] == 1 and end["kv_frames"] == 4
    assert end["mtp_kv_blocks"] == [0]
    keys = {wire.frame_key(k, h) for k, h, _ in got_frames}
    assert keys == wire.expected_keys(m, end)
    assert "kv/0/0/0/k" in keys and "gdn/1/0/conv" in keys and "mtp_kv/0/1/v" in keys
    assert wire.mtp_kv_blocks(m, end) == [0]


def test_checksum_mismatch_fails_closed():
    m = _manifest(gdn=None)
    raw = bytearray(wire.encode_json_frame(wire.MANIFEST, m))
    frame = bytearray(b"".join(wire.data_frame_parts(
        wire.KV_BLOCK, {"block": 0, "card": 0, "layer": 0, "which": "k"}, b"payload")))
    frame[-1] ^= 0xFF
    raw += frame
    raw += wire.encode_json_frame(wire.END, {"blocks": 1, "kv_frames": 1, "frames": 1, "ok": True})
    with pytest.raises(wire.WireError, match="xxh64 mismatch"):
        wire.read_stream(io.BytesIO(raw))


def test_sender_receiver_roundtrip():
    arena = Arena(1 << 20, prefault=False)
    rx = Receiver(arena, host="127.0.0.1", port=0, verify=True)
    try:
        m = _manifest()
        frames = _frames(m)
        st = Sender("127.0.0.1", rx.port).send_handoff(m, frames)
        assert st.frames == len(frames)
        h = rx.wait(m["req_id"], timeout=5)
        assert h is not None and h.complete.is_set()
        assert set(h.frames) == wire.expected_keys(m, h.end)
        assert h.end["ok"] is True
        rx.release(m["req_id"])
    finally:
        rx.close()


def test_frame_key_rejects_unknown_kind():
    with pytest.raises(wire.WireError):
        wire.frame_key(99, {})
