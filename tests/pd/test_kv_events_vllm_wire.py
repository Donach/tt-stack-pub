"""kv_events against the exact msgspec shapes vLLM 0.32 publishes (vllm/distributed/kv_events.py).

``EventBatch`` is array_like, ``KVCacheEvent`` is a *tagged map* (tag field ``type``), ``omit_defaults`` drops
trailing/None defaults. The structs below mirror vLLM's definitions (Apache-2.0) so the host test needs no vLLM.
Verified once against a real ``vllm.distributed.kv_events.ZmqEventPublisher`` (vLLM 0.32.0, 2026-12-22).
"""
from typing import Any

import msgspec

import kv_events


class EventBatch(msgspec.Struct, array_like=True, omit_defaults=True, gc=False):
    ts: float
    events: list[Any]
    data_parallel_rank: int | None = None


class KVCacheEvent(msgspec.Struct, omit_defaults=True, gc=False, tag=True):
    pass


class BlockStored(KVCacheEvent):
    block_hashes: list[bytes]
    parent_block_hash: bytes | None
    token_ids: list[int]
    block_size: int
    lora_id: int | None
    medium: str | None
    lora_name: str | None
    extra_keys: list[tuple[Any, ...] | None] | None = None
    group_idx: int | None = None
    kv_cache_spec_kind: str | None = None
    kv_cache_spec_sliding_window: int | None = None
    locality: str | None = None
    ownership: str | None = None
    session_id: str | None = None


class BlockRemoved(KVCacheEvent):
    block_hashes: list[bytes]
    medium: str | None
    group_idx: int | None = None
    locality: str | None = None
    ownership: str | None = None


class AllBlocksCleared(KVCacheEvent):
    pass


def _enc(events, rank=None):
    return msgspec.msgpack.encode(EventBatch(ts=1.0, events=events, data_parallel_rank=rank))


def test_real_struct_encoding_is_tagged_map_and_consumed():
    toks = list(range(100, 116))
    hs = [bytes([i]) * 32 for i in (1, 2)]
    raw = _enc([BlockStored(block_hashes=hs, parent_block_hash=None, token_ids=toks, block_size=8, lora_id=None,
                            medium="GPU", lora_name=None, group_idx=0)])
    plain = msgspec.msgpack.decode(raw)
    assert isinstance(plain, list) and isinstance(plain[1][0], dict) and plain[1][0]["type"] == "BlockStored"
    idx = kv_events.PrefixCacheIndex()
    assert idx.apply_payload(raw) == 1
    assert idx.held(toks) == 16 and idx.held(toks[:12]) == 8 and idx.held([0] + toks[1:]) == 0
    idx.apply_payload(_enc([BlockRemoved(block_hashes=[hs[1]], medium="GPU", group_idx=0)], rank=0))
    assert idx.held(toks) == 8
    idx.apply_payload(_enc([AllBlocksCleared()]))
    assert idx.held(toks) == 0 and idx.stats["cleared"] == 1
    assert idx.stats["dropped_events"] == 0


def test_omit_defaults_drops_group_idx_none_without_error():
    toks = list(range(8))
    raw = _enc([BlockStored(block_hashes=[b"a" * 32], parent_block_hash=None, token_ids=toks, block_size=8,
                            lora_id=None, medium=None, lora_name=None)])
    idx = kv_events.PrefixCacheIndex()
    idx.apply_payload(raw)
    assert idx.held(toks) == 8
