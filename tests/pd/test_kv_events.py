import time
import uuid
from pathlib import Path

import msgspec
import pytest
import zmq

import kv_events
import router
from tracker import PrefixTracker


def _payload(events, ts=1.0):
    return msgspec.msgpack.encode([ts, events, None])


def _stored(hashes, parent, tokens, bs, group=0):
    return {
        "type": "BlockStored",
        "block_hashes": hashes,
        "parent_block_hash": parent,
        "token_ids": tokens,
        "block_size": bs,
        "lora_id": None,
        "medium": "GPU",
        "lora_name": None,
        "group_idx": group,
    }


def _removed(hashes, group=0):
    return {"type": "BlockRemoved", "block_hashes": hashes, "medium": "GPU", "group_idx": group}


def test_prefix_index_chain_and_eviction():
    idx = kv_events.PrefixCacheIndex()
    bs = 4
    a, b, c = [1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]
    idx.apply_batch([1.0, [_stored([b"h1", b"h2"], None, a + b, bs)], None])
    assert idx.seen and idx.held(a) == 4
    assert idx.held(a + b) == 8
    assert idx.held(a + b + c) == 8
    assert idx.held([99, 2, 3, 4]) == 0
    # Remove the root: the child cannot be reached from position 0.
    idx.apply_batch([2.0, [_removed([b"h1"])], None])
    assert idx.held(a + b) == 0
    assert idx.stats["removed"] == 1
    # AllBlocksCleared.
    idx.apply_batch([3.0, [{"type": "AllBlocksCleared"}], None])
    assert idx.held(a) == 0 and idx.stats["cleared"] == 1


def test_prefix_index_groups_and_block_sizes():
    idx = kv_events.PrefixCacheIndex()
    bs = 2
    toks = [10, 11, 12, 13]
    ev = _stored([b"x1", b"x2"], None, toks, bs, group=0)
    idx.apply_batch([1.0, [ev], None])
    assert idx.held(toks) == 4
    # Same hashes stored by another KV group: removing one group keeps the chain.
    idx.apply_batch([2.0, [_stored([b"x1", b"x2"], None, toks, bs, group=1)], None])
    idx.apply_batch([3.0, [_removed([b"x1"], group=0)], None])
    assert idx.held(toks) == 4
    idx.apply_batch([4.0, [_removed([b"x1"], group=1)], None])
    assert idx.held(toks) == 0


def test_prefix_index_max_blocks_cap():
    idx = kv_events.PrefixCacheIndex(max_blocks=2)
    idx.apply_batch([1.0, [_stored([b"a", b"b", b"c"], None, [1, 2, 3, 4, 5, 6], 2)], None])
    assert idx.snapshot()["blocks"] == 2
    assert idx.held([1, 2]) == 0


def test_router_uses_kv_events_when_seen():
    r = object.__new__(router.Router)
    r.cfg = router.RouterConfig(kv_events_endpoint="ipc:///unused")
    r.kv_index = kv_events.PrefixCacheIndex()
    r.tracker = PrefixTracker(capacity_tokens=1000, block=4)
    r.trust = 1.0
    r.rtx_pool = 1000
    toks = [1, 2, 3, 4, 5, 6, 7, 8]
    r.tracker.update("s", toks)
    # No events seen yet: fall back to the tracker.
    assert r.gpu_prefix_lcp("s", toks) == (8, "tracker")
    r.kv_index.apply_batch([1.0, [_stored([b"k1", b"k2"], None, toks, 4)], None])
    assert r.gpu_prefix_lcp("s", toks) == (8, "kv-events")
    assert r.gpu_prefix_lcp("s", toks[:4]) == (4, "kv-events")


def test_zmq_subscriber_receives_batches(tmp_path):
    endpoint = f"ipc://{tmp_path / 'kv-events.sock'}"
    ctx = zmq.Context.instance()
    pub = ctx.socket(zmq.PUB)
    pub.setsockopt(zmq.LINGER, 0)
    pub.bind(endpoint)
    index = kv_events.PrefixCacheIndex()
    sub = kv_events.KVEventSubscriber(endpoint, index)
    sub.start()
    try:
        toks = [21, 22, 23, 24]
        payload = _payload([_stored([b"z1"], None, toks, 4)])
        deadline = time.monotonic() + 5
        seq = 0
        while not index.seen and time.monotonic() < deadline:
            pub.send_multipart([b"", seq.to_bytes(8, "big"), payload])
            seq += 1
            time.sleep(0.05)
        assert index.seen and index.held(toks) == 4
        assert sub.stats["connected"] >= 1 and sub.stats["batches"] >= 1
    finally:
        sub.stop()
        pub.close(linger=0)
