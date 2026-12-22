import uuid

import pytest

import router
import wire
from broker import Broker
from receiver import Receiver
from ring import Arena
from sender import Sender


def _manifest(req_id):
    return {
        "v": 1, "wire_minor": 0, "req_id": req_id, "model": "test-model",
        "token_ids": [1, 2], "n_tokens": 2, "prefix_tokens": 0, "tt_block": 2048,
        "cards": 1,
        "kv": {"layers": 1, "nkv_per_card": 1, "head_dim": 256, "k_fmt": "bfp8_b", "v_fmt": "bfp4_b"},
        "gdn": None, "mtp_tail": None, "layout_version": 1, "hash": "xxh64",
    }


def _frames():
    return [
        (wire.KV_BLOCK, {"block": 0, "card": 0, "layer": 0, "which": "k"}, b"k"),
        (wire.KV_BLOCK, {"block": 0, "card": 0, "layer": 0, "which": "v"}, b"v"),
    ]


def test_probe_fails_fast_when_tt_answered_without_export():
    arena = Arena(1 << 20, prefault=False)
    rx = Receiver(arena, host="127.0.0.1", port=0, verify=True)
    name = f"pd-test-{uuid.uuid4().hex[:12]}"
    broker = Broker(rx, name=name, ranks=1)
    try:
        probe = router.BrokerProbe(name)
        res = probe.wait("never-exported", timeout=30, absent_timeout_s=0.1)
        assert res["ready"] is False
        assert "export not started" in res["error"]
    finally:
        broker.close()
        rx.close()


def test_probe_waits_for_complete_handoff():
    arena = Arena(1 << 20, prefault=False)
    rx = Receiver(arena, host="127.0.0.1", port=0, verify=True)
    name = f"pd-test-{uuid.uuid4().hex[:12]}"
    broker = Broker(rx, name=name, ranks=1)
    try:
        hid = "handoff-ok"
        m = _manifest(hid)
        Sender("127.0.0.1", rx.port).send_handoff(m, _frames())
        res = router.BrokerProbe(name).wait(hid, timeout=5, absent_timeout_s=0.5)
        assert res["ready"] is True and res["frames"] == 2
        rx.release(hid)
    finally:
        broker.close()
        rx.close()
