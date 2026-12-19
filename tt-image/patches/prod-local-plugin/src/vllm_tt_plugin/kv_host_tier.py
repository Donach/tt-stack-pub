# SPDX-License-Identifier: Apache-2.0
"""QWEN36_KV_HOST_TIER: host RAM as a second prefix-cache tier under the S12P arm (docs/KV-HOST-TIER.md).

vLLM's OffloadingConnector does the scheduler half, with the finished-request bound and store guard below: it hashes
every full 2048-token chunk of a prompt,
stores each newly computed chunk to the offload medium (write-through, prompt only), keeps an LRU over the medium's
blocks, and on a request whose device prefix-cache hit is shorter than its offloaded prefix it allocates device
blocks, emits a load job and parks the request in WAITING_FOR_REMOTE_KVS until the worker reports the load done.
Hybrid models are supported there: a GDN (Mamba, align mode) group is a 1-chunk "sliding window", so only the state
at the hit's last chunk is stored and loaded.

This module is the TT medium:
  * TTHostTierSpec    -- the spec: vLLM's CPUOffloadingManager (LRU, block ids are host slots) sized from
                         QWEN36_KV_HOST_TIER_GIB / the attention chunk's bytes, and the TT worker.
  * TTHostTierConnector -- OffloadingConnector without the torch KV registration (the TT caches are ttnn tensors).
  * TierBackend       -- runs the jobs on the device, synchronously, at points the runner chooses:
      attention chunk (one 2048-token block, 16 layers x K bf8 / V bf4, both cards):
        store = per cache: tensor-args ttnn.slice of block b (start/end are device tensors, ONE program for every b;
                the literal-begins slice recompiles per block id) into a per-cache device output, then a
                non-blocking copy_device_to_host_tensor into a host tensor; one synchronize per block.
        load  = per cache: copy_host_to_device_tensor into a staging block, paged_fill_cache into block b' (copies
                tiles, no dtype cast).  Bit-exact both ways (boot self-test below; probe
                bench/runs/kv-host-tier-pcie-20261026T083320Z.jsonl).
      GDN chunk (one of the 3 GDN groups): the payload is the PrefixCache Checkpoint itself (host tensors, immutable
        after publication), so a store keeps a reference and a load re-registers it on the destination block. No
        device traffic: the resume path already restores GDN state from host snapshots.
Every job runs to completion before the runner continues, so a job is always "finished" in the step it was submitted
and no device block is read or written behind the scheduler's back.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector
from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadingManager,
    OffloadingSpec,
    OffloadingWorker,
    TransferResult,
)

try:  # the plugin's logger reaches the server log (vLLM's init_logger only configures the "vllm" namespace)
    from vllm_tt_plugin.logger import init_tt_logger as _init_logger
except ImportError:  # host tests
    _init_logger = init_logger
logger = _init_logger(__name__)

ENV = "QWEN36_KV_HOST_TIER"
ENV_GIB = "QWEN36_KV_HOST_TIER_GIB"
ENV_MUSTFAIL = "QWEN36_KV_HOST_TIER_MUSTFAIL"
# Stores without a host wait (default on): slice + non-blocking D2H into the slot's preallocated host buffers, ordered on
# the command queue behind the step's forward; the host only waits before a load (whose H2D reads host memory at
# enqueue). Off: every store block synchronizes (the first gated version: ~39 ms/block in serving vs 13.4 in the probe,
# because each job's first sync also waited out the step's forward).
ENV_ASYNC_STORE = "QWEN36_KV_HOST_TIER_ASYNC_STORE"
# Staging ring (default on): every D2H/H2D goes through a fixed set of host tensors (a ring of STAGING_SETS for
# stores, one set for loads), so tt-metal's per-read try_pin always hits the same buffers; slots hold plain byte
# copies (per cache, per card). v2 read into ~27k distinct slot buffers and its stores cost ~40 ms/block of host time
# in serving vs 13.4 ms in the probe (one reused set). Off: the v2 path (requires ASYNC_STORE semantics as above).
ENV_STAGING = "QWEN36_KV_HOST_TIER_STAGING"
STAGING_SETS = 4
# Copy-out thread (default off; cold-pp lever): a staged store's ring set is copied out to its slot's bytes on one
# worker thread instead of the engine thread (10.0 ms/block of the 26.4 ms/block store cost in serving: 240 blocks,
# store_s 3.939 + store_copy_s 2.408, bench/runs/ttx-sweep32k-s12-prefix-host-vsplit-ab20261030T152205Z-r0-B1.server.log).
# The copies run in submission order (one worker), a ring set is reused only after its copy-out finished, and drain()
# (every load, the self-test) waits for all of them, so a load never reads a slot whose bytes are still in flight.
ENV_COPY_THREAD = "QWEN36_KV_HOST_TIER_COPY_THREAD"
ENV_STORE_GUARD = "QWEN36_KV_HOST_TIER_STORE_GUARD"
STORE_SKIPPED = "vllm:kv_offload_store_skipped_mismatch"
CONNECTOR = "TTHostTierConnector"
MODULE = "vllm_tt_plugin.kv_host_tier"

# The runner's TierBackend, set once the KV caches exist (worker process only).
_BACKEND: "TierBackend | None" = None


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def host_gib() -> float:
    v = float(os.environ.get(ENV_GIB, "0") or 0)
    if v <= 0:
        raise ValueError(f"{ENV}=1 needs {ENV_GIB}=<host GiB for the tier> > 0")
    return v


# Attention chunk = one 2048-token block of the served geometry: 16 layers x 2 heads/card x 2048 x 256, K bfp8_b
# (1088 B/tile) + V bfp4_b (576 B/tile), two cards. Measured 27,262,976 B/card (probe record above).
ATTN_KEY_BYTES = 2 * 16 * (2 * 2048 * 256 // 1024) * (1088 + 576)


def kv_transfer_config(gib: float) -> dict:
    """The --kv-transfer-config the arm serves with (also checked by the runner)."""
    return {
        "kv_connector": CONNECTOR,
        "kv_connector_module_path": MODULE,
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "spec_name": "TTHostTierSpec",
            "spec_module_path": MODULE,
            "host_gib": gib,
            "offload_prompt_only": True,
            "eviction_policy": "lru",
        },
    }


class TTHostTierSpec(OffloadingSpec):
    @classmethod
    def build_metric_definitions(cls, extra_config):
        # The manager is vLLM's CPUOffloadingManager, which emits the CPU spec's gauges/histograms; the Prometheus
        # side asserts every emitted key was defined (boot 20261026T105611Z died on the first request without this).
        from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
        from vllm.v1.kv_offload.base import OffloadingCounterMetadata

        definitions = dict(CPUOffloadingSpec.build_metric_definitions(extra_config))
        definitions[STORE_SKIPPED] = OffloadingCounterMetadata(
            documentation="Request store attempts skipped because hash and block ranges disagree.",
        )
        return definitions

    def __init__(self, config):
        super().__init__(config)
        gib = float(self.extra_config.get("host_gib") or host_gib())
        if self.blocks_per_chunk != 1:
            raise ValueError("TT host tier: one offload chunk per 2048-token block (blocks_per_chunk=1)")
        # Capacity in keys. A key is one group's chunk: the attention chunk (ATTN_KEY_BYTES) or one GDN group's
        # checkpoint (~25 MiB). Sized by the larger, so the byte budget is an upper bound.
        self.num_blocks = int(gib * (1 << 30)) // ATTN_KEY_BYTES
        if self.num_blocks < 16:
            raise ValueError(f"TT host tier: {gib} GiB holds {self.num_blocks} chunks; give it more")
        self.gib = gib
        self._manager: OffloadingManager | None = None
        self._worker: TTHostTierWorker | None = None

    def get_manager(self) -> OffloadingManager:
        if self._manager is None:
            from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager

            self._manager = CPUOffloadingManager(
                num_blocks=self.num_blocks,
                cache_policy=self.extra_config.get("eviction_policy", "lru"),
                enable_events=self.kv_events_config.enable_kv_cache_events,
            )
        return self._manager

    def get_worker(self, kv_caches=None) -> OffloadingWorker:
        if self._worker is None:
            self._worker = TTHostTierWorker()
        return self._worker


def install_store_safety(scheduler) -> None:
    """Fix vLLM 0.26's finished-request bound; validate each store before reserving host slots.

    Bind only this connector instance, leaving other offloading connectors untouched. The upstream store builder
    still owns job creation, block flush tracking and completion. See docs/incidents/2026-11-09-tt-offload-assert.md.
    """
    if getattr(scheduler, "_tt_store_safety", False):
        return
    from copy import copy

    calc_tokens = scheduler._calc_num_offloadable_tokens
    build_stores = scheduler._build_store_jobs
    guard = os.environ.get(ENV_STORE_GUARD, "1") != "0"

    def bounded_tokens(req_status, num_computed_tokens):
        # Finished includes client abort during partial prefill, or after preemption (computed resets to zero).
        # num_tokens includes the uncomputed prompt suffix and, on normal completion, the last sampled token.
        if req_status.req.is_finished():
            num_computed_tokens = min(num_computed_tokens, req_status.req.num_computed_tokens)
        return calc_tokens(req_status, num_computed_tokens)

    def guarded_stores(output):
        skipped = set()
        bpc = scheduler.config.blocks_per_chunk
        for req_id in dict.fromkeys((*output.num_scheduled_tokens, *(output.finished_req_ids or ()))):
            state = scheduler._req_status.get(req_id)
            if state is None:
                continue
            req = state.req
            end = req.num_tokens if req.is_finished() else req.num_computed_tokens + output.num_scheduled_tokens[req_id]
            end = bounded_tokens(state, end)
            for group, blocks in zip(scheduler.config.kv_group_configs, state.group_states):
                start = blocks.next_stored_chunk_idx
                stop = state.storable_chunks(group, end)
                if stop <= start:
                    continue
                keys = len(blocks.offload_keys[start:stop])
                ids = len(blocks.block_ids[start * bpc + bpc - 1:stop * bpc:bpc])
                # Also reject equal-but-short slices: silently advancing over missing chunks loses cache coverage.
                if keys == ids == stop - start:
                    continue
                scheduler._connector_stats.increase_counter(STORE_SKIPPED)
                logger.warning(
                    "QWEN36_KV_HOST_TIER store skipped: req=%s status=%s computed=%d tokens=%d "
                    "group=%d chunks=[%d,%d) keys=%d blocks=%d blocks_per_chunk=%d",
                    req_id, req.status, req.num_computed_tokens, req.num_tokens,
                    group.group_idx, start, stop, keys, ids, bpc,
                )
                skipped.add(req_id)
                # Preserve in-flight load/store jobs and their completion/flush bookkeeping.
                scheduler._maybe_cleanup_finished_req(req_id, state)
                break
        if skipped:
            output = copy(output)
            output.num_scheduled_tokens = {k: v for k, v in output.num_scheduled_tokens.items() if k not in skipped}
            output.finished_req_ids = set(output.finished_req_ids or ()) - skipped
        return build_stores(output)

    scheduler._calc_num_offloadable_tokens = bounded_tokens
    if guard:
        scheduler._build_store_jobs = guarded_stores
    scheduler._tt_store_safety = True
    logger.info("QWEN36_KV_HOST_TIER finished-store bound engaged; %s %s", ENV_STORE_GUARD,
                "engaged" if guard else "disabled (upstream assertions active)")


class TTHostTierConnector(OffloadingConnector):
    """OffloadingConnector whose worker does not need torch KV tensors: register_kv_caches builds the TT worker."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.connector_scheduler is not None:
            install_store_safety(self.connector_scheduler)

    def register_kv_caches(self, kv_caches=None):
        assert self.connector_worker is not None
        self.connector_worker._init_worker(None)

    def flush_stores_now(self) -> None:
        """Submit this step's store jobs immediately (stock: deferred to the next step's start_kv_transfers)."""
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import OffloadingConnectorMetadata

        w = self.connector_worker
        assert w is not None
        w.prepare_store_kv(self._connector_metadata)
        w.start_kv_transfers(OffloadingConnectorMetadata(load_jobs={}, store_jobs={}, jobs_to_flush=set()))


class TTHostTierWorker(OffloadingWorker):
    """Queues jobs; TierBackend.run executes them (the runner calls it where device order is safe)."""

    def __init__(self):
        self.pending: list[tuple[str, int, Any, Any]] = []
        self.finished: list[TransferResult] = []

    def submit_store(self, job_id: int, src_spec: GPULoadStoreSpec, dst_spec: LoadStoreSpec) -> bool:
        self.pending.append(("store", job_id, src_spec, dst_spec))
        return True

    def submit_load(self, job_id: int, src_spec: LoadStoreSpec, dst_spec: GPULoadStoreSpec) -> bool:
        self.pending.append(("load", job_id, src_spec, dst_spec))
        return True

    def get_finished(self) -> list[TransferResult]:
        out, self.finished = self.finished, []
        return out

    def wait(self, job_ids: set[int]) -> None:
        if _BACKEND is None:
            raise RuntimeError("QWEN36_KV_HOST_TIER: wait() before the backend exists")
        _BACKEND.run()


class TierBackend:
    """Device side of the tier. One instance per worker; owns the host slots and the device staging."""

    def __init__(self, model, prefix_cache, kv_cache_config, attention_group: int, mamba_groups: list[int]):
        import torch
        import ttnn

        self.ttnn, self.torch = ttnn, torch
        self.model = model  # the vLLM-facing wrapper (prefix_cache_* live there); model.model[0] is the TT model
        tt = model.model[0]
        self.mesh = tt.mesh_device
        caches = tt._paged_kv_caches
        if caches is None or len(caches) != 16:
            raise RuntimeError("QWEN36_KV_HOST_TIER needs the 16 allocated attention KV cache pairs")
        self.flat = [c for pair in caches for c in pair]
        shapes = {tuple(int(x) for x in c.shape) for c in self.flat}
        if len(shapes) != 1:
            raise RuntimeError(f"QWEN36_KV_HOST_TIER: caches differ in shape {shapes}")
        self.nb, self.nkv, self.bs, self.hd = next(iter(shapes))
        # The device pool may carry blocks past vLLM's (393 vs 392 on S12P: a pad/scratch block). The tier only ever
        # touches vLLM's block ids [1, num_blocks); the slice program addresses the physical dim (self.nb).
        self.nvb = int(kv_cache_config.num_blocks)
        if self.nb < self.nvb or self.bs != 2048:
            raise RuntimeError(f"QWEN36_KV_HOST_TIER: cache shape {shapes} vs num_blocks {kv_cache_config.num_blocks}")
        self.prefix_cache = prefix_cache
        self.attention_group = attention_group
        self.mamba_groups = set(mamba_groups)
        self.slots: dict[int, Any] = {}  # host slot (CPU block id) -> payload
        self.stats = {"store_jobs": 0, "load_jobs": 0, "attn_stored": 0, "attn_loaded": 0, "gdn_stored": 0,
                      "gdn_loaded": 0, "store_s": 0.0, "load_s": 0.0, "bytes_stored": 0, "bytes_loaded": 0}
        rep = ttnn.ReplicateTensorToMesh(self.mesh)
        self._rep = rep
        # Same construction as the validated probe: per-card [1, nkv, 2048, 256] tiles, sharded on heads.
        self._shard = ttnn.ShardTensorToMesh(self.mesh, dim=1)
        z = torch.zeros(1, 2 * self.nkv, self.bs, self.hd, dtype=torch.bfloat16)

        def empty(dtype):
            return ttnn.from_torch(z, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._shard)

        self.outs = [empty(c.dtype) for c in self.flat]
        self.staging = {c.dtype: empty(c.dtype) for c in self.flat}
        z4 = torch.zeros(4, dtype=torch.int32)
        self.se = [ttnn.from_torch(z4, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                                   mesh_mapper=rep) for _ in range(2)]
        self.pt = ttnn.from_torch(torch.zeros(1, 1, dtype=torch.int32), dtype=ttnn.int32,
                                  layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh, mesh_mapper=rep)
        self.block_bytes = sum(int(o.buffer_num_pages()) * int(o.buffer_page_size()) for o in self.outs) * 2
        self.async_store = os.environ.get(ENV_ASYNC_STORE, "1") == "1"
        self._d2h_pending = False
        self.staging_on = os.environ.get(ENV_STAGING, "1") == "1"
        if self.staging_on:
            # Fixed host tensors (blocking from_device once): the store ring and one load set, with their per-card
            # shard bytes as zero-copy uint8 views (the boot self-test proves the views alias the read/written memory).
            self.ring = [[ttnn.from_device(o) for o in self.outs] for _ in range(STAGING_SETS)]
            self.ring_views = [self._views(s) for s in self.ring]
            self.ring_pending: list[list | None] = [None] * STAGING_SETS
            self.ring_next = 0
            self.load_set = [ttnn.from_device(o) for o in self.outs]
            self.load_views = self._views(self.load_set)
            for k in ("store_sync_s", "store_copy_s", "load_copy_s"):
                self.stats[k] = 0.0
        self._export_state_init()
        self.copy_thread = self.staging_on and os.environ.get(ENV_COPY_THREAD, "0") == "1"
        if os.environ.get(ENV_COPY_THREAD, "0") == "1" and not self.staging_on:
            raise RuntimeError(f"{ENV_COPY_THREAD}=1 needs the staging ring ({ENV_STAGING}=1)")
        if self.copy_thread:
            from concurrent.futures import ThreadPoolExecutor

            self._copier = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvtier-copy")
            self.ring_future: list = [None] * STAGING_SETS
            self.stats["store_copy_wait_s"] = 0.0
            logger.info(f"QWEN36_KV_HOST_TIER_COPY_THREAD engaged: staged store copy-out on one worker thread "
                        f"({STAGING_SETS} ring sets, FIFO, drained before every load)")

    def _views(self, hosts: list) -> list:
        """Writable zero-copy uint8 views of each host tensor's two per-card shards, flattened [cache0 card0, cache0
        card1, cache1 card0, ...]."""
        out = []
        for h in hosts:
            hb = h.host_buffer()
            for col in range(2):
                v = self.torch.from_dlpack(hb.get_shard(self.ttnn.MeshCoordinate(0, col)))
                if not v.is_contiguous():
                    raise RuntimeError("QWEN36_KV_HOST_TIER: host shard view is not contiguous")
                out.append(v.view(-1).view(self.torch.uint8))
        return out

    def _copy_out(self, k: int, tgt: list) -> None:
        t0 = time.perf_counter()
        for src, dst in zip(self.ring_views[k], tgt):
            dst.copy_(src)
        self.stats["store_copy_s"] += time.perf_counter() - t0

    def _ring_wait(self, k: int | None = None) -> None:
        """QWEN36_KV_HOST_TIER_COPY_THREAD: wait for ring set k's copy-out (all sets when k is None)."""
        if not getattr(self, "copy_thread", False):
            return
        t0 = time.perf_counter()
        for i in (range(STAGING_SETS) if k is None else (k,)):
            f = self.ring_future[i]
            if f is not None:
                self.ring_future[i] = None
                f.result()  # re-raises a copy failure on the engine thread
        self.stats["store_copy_wait_s"] += time.perf_counter() - t0

    def _ring_flush(self) -> None:
        """Wait for every in-flight staged D2H, then copy each pending ring set out to its slot's bytes (on the copy
        thread when QWEN36_KV_HOST_TIER_COPY_THREAD=1)."""
        if not any(p is not None for p in self.ring_pending):
            return
        t0 = time.perf_counter()
        self.ttnn.synchronize_device(self.mesh)
        self._d2h_pending = False
        t1 = time.perf_counter()
        threaded = getattr(self, "copy_thread", False)
        for k, tgt in enumerate(self.ring_pending):
            if tgt is not None:
                if threaded:
                    self._ring_wait(k)  # FIFO already orders it; kept explicit: one future per set
                    self.ring_future[k] = self._copier.submit(self._copy_out, k, tgt)
                else:
                    for src, dst in zip(self.ring_views[k], tgt):
                        dst.copy_(src)
                self.ring_pending[k] = None
        self.stats["store_sync_s"] += t1 - t0
        if not threaded:
            self.stats["store_copy_s"] += time.perf_counter() - t1

    def _store_staged(self, b: int, dst: list | None) -> list:
        k = self.ring_next
        self.ring_next = (k + 1) % STAGING_SETS
        if self.ring_pending[k] is not None:
            self._ring_flush()
        self._ring_wait(k)  # the copy-out still reading ring set k must finish before a D2H overwrites it
        ttnn = self.ttnn
        ttnn.copy_host_to_device_tensor(self._host_i32([b, 0, 0, 0]), self.se[0])
        ttnn.copy_host_to_device_tensor(self._host_i32([b + 1, self.nkv, self.bs, self.hd]), self.se[1])
        for c, o, h in zip(self.flat, self.outs, self.ring[k]):
            ttnn.slice(c, self.se[0], self.se[1], slice_dim=0, num_devices=self.nb, output_tensor=o)
            ttnn.copy_device_to_host_tensor(o, h, blocking=False)
        if dst is None or len(dst) != len(self.ring_views[k]):
            dst = [self.torch.empty_like(v) for v in self.ring_views[k]]
        self.ring_pending[k] = dst
        self._d2h_pending = True
        return dst

    def _export_state_init(self) -> None:
        """QWEN36_PD_EXPORT (pd_export.py) state. With the exporter off (export_hook False) run() records no staged
        blocks; it still asks export_pinned() before reusing a slot's bytes, which is an empty-dict lookup under a lock
        (always False: nothing pins without the exporter). With it on, run() records the attention blocks it stages
        (device block id -> the slot's per-card byte list), and a slot whose bytes a sender thread still holds is not
        reused as the target of a later store (export_pin); that store gets fresh host bytes instead, which the
        exporter bounds by capping its queued bytes and failing stuck sends (pd_export.ENV_MAX_QUEUED_MB / ENV_SEND_S)."""
        self.export_hook = False
        self.staged_attn: dict[int, list] = {}
        self._export_pins: dict[int, int] = {}
        self._export_lock = threading.Lock()  # pins are dropped on the sender threads

    def export_pin(self, lst: list) -> None:
        with self._export_lock:
            self._export_pins[id(lst)] = self._export_pins.get(id(lst), 0) + 1

    def export_unpin(self, lst: list) -> None:
        with self._export_lock:
            k = id(lst)
            n = self._export_pins.get(k, 0) - 1
            if n > 0:
                self._export_pins[k] = n
            else:
                self._export_pins.pop(k, None)

    def export_pinned(self, lst: list) -> bool:
        with self._export_lock:
            return id(lst) in self._export_pins

    # ---- device primitives ----
    def _host_i32(self, vals, shape=None):
        t = self.torch.tensor(vals, dtype=self.torch.int32)
        if shape is not None:
            t = t.reshape(shape)
        dt = self.ttnn.uint32 if shape is None else self.ttnn.int32
        return self.ttnn.from_torch(t, dtype=dt, layout=self.ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep)

    def _check_block(self, b):
        b = int(b)
        if not 0 < b < self.nvb:
            raise RuntimeError(f"QWEN36_KV_HOST_TIER: invalid device block {b}")
        return b

    def store_block(self, b: int, dst: list | None = None, sync: bool = True) -> list:
        """Copy device block b to host. dst: the slot's previous host buffers (reused: no allocation); sync=False
        leaves the D2H in flight (ordered on the CQ; drained by drain() before any load reads host memory)."""
        ttnn = self.ttnn
        b = self._check_block(b)
        if self.staging_on:
            out = self._store_staged(b, dst)
            if sync:
                self._ring_flush()
            return out
        ttnn.copy_host_to_device_tensor(self._host_i32([b, 0, 0, 0]), self.se[0])
        ttnn.copy_host_to_device_tensor(self._host_i32([b + 1, self.nkv, self.bs, self.hd]), self.se[1])
        for c, o in zip(self.flat, self.outs):
            ttnn.slice(c, self.se[0], self.se[1], slice_dim=0, num_devices=self.nb, output_tensor=o)
        if dst is None:
            hosts = [ttnn.from_device(o, blocking=False) for o in self.outs]
        else:
            if len(dst) != len(self.outs):
                raise RuntimeError("QWEN36_KV_HOST_TIER: reused host buffers have the wrong number of caches")
            for o, h in zip(self.outs, dst):
                ttnn.copy_device_to_host_tensor(o, h, blocking=False)
            hosts = dst
        if sync:
            ttnn.synchronize_device(self.mesh)
        else:
            self._d2h_pending = True
        return hosts

    def drain(self) -> None:
        if self.staging_on:
            self._ring_flush()
            self._ring_wait()
            return
        if self._d2h_pending:
            self.ttnn.synchronize_device(self.mesh)
            self._d2h_pending = False

    def load_block(self, hosts: list, b: int) -> None:
        ttnn = self.ttnn
        b = self._check_block(b)
        self.drain()  # an async store may still be writing these (or other) host buffers
        if self.staging_on:
            if len(hosts) != len(self.load_views):
                raise RuntimeError("QWEN36_KV_HOST_TIER: attention payload has the wrong number of shards")
            t0 = time.perf_counter()
            for src, dst in zip(hosts, self.load_views):
                dst.copy_(src)
            self.stats["load_copy_s"] += time.perf_counter() - t0
            hosts = self.load_set
        if len(hosts) != len(self.flat):
            raise RuntimeError("QWEN36_KV_HOST_TIER: attention payload has the wrong number of caches")
        ttnn.copy_host_to_device_tensor(self._host_i32([b], shape=(1, 1)), self.pt)
        for c, h in zip(self.flat, hosts):
            st = self.staging[c.dtype]
            ttnn.copy_host_to_device_tensor(h, st)
            ttnn.experimental.paged_fill_cache(c, st, self.pt, batch_idx=0)
        ttnn.synchronize_device(self.mesh)

    # ---- jobs ----
    def _groups(self, spec: GPULoadStoreSpec):
        sizes = list(spec.group_sizes)
        ids = [int(x) for x in spec.block_ids]
        out, i = [], 0
        for g, n in enumerate(sizes):
            out.append((g, ids[i:i + n]))
            i += n
        return out

    def run(self) -> int:
        """Execute every queued job now (device-synchronous). Returns the number of jobs run."""
        w = _worker()
        if not w.pending:
            return 0
        flush = getattr(self.model, "_ph_flush", None)
        if flush is not None:
            flush()
        jobs, w.pending = w.pending, []
        for kind, job_id, src, dst in jobs:
            t0 = time.perf_counter()
            moved = 0
            if kind == "store":
                slots = [int(x) for x in dst.block_ids]
                k = 0
                for g, blocks in self._groups(src):
                    for b in blocks:
                        slot = slots[k]
                        k += 1
                        if g == self.attention_group:
                            old = self.slots.get(slot)
                            dst = old[1] if old is not None and old[0] == "attn" else None
                            if dst is not None and self.export_pinned(dst):
                                dst = None  # a pd-export sender still reads these bytes
                            self.slots[slot] = ("attn", self.store_block(b, dst, sync=not self.async_store))
                            if self.export_hook:
                                self.staged_attn[int(b)] = self.slots[slot][1]
                            moved += self.block_bytes
                            self.stats["attn_stored"] += 1
                        elif g in self.mamba_groups:
                            cp = self.prefix_cache.cached.get(int(b))
                            if cp is None or cp.group != g:
                                raise RuntimeError(f"QWEN36_KV_HOST_TIER: store of GDN group {g} block {b} has no "
                                                   "checkpoint (the align-mode chunk end was never snapshotted)")
                            self.slots[slot] = ("gdn", cp)
                            self.stats["gdn_stored"] += 1
                        else:
                            raise RuntimeError(f"QWEN36_KV_HOST_TIER: unknown group {g}")
                if k != len(slots):
                    raise RuntimeError("QWEN36_KV_HOST_TIER: store spec block/slot count mismatch")
                self.stats["store_jobs"] += 1
                self.stats["store_s"] += time.perf_counter() - t0
                self.stats["bytes_stored"] += moved
            else:
                slots = [int(x) for x in src.block_ids]
                k = 0
                for g, blocks in self._groups(dst):
                    for b in blocks:
                        payload = self.slots.get(slots[k])
                        k += 1
                        if payload is None:
                            raise RuntimeError(f"QWEN36_KV_HOST_TIER: load from empty host slot {slots[k - 1]}")
                        kind_p, data = payload
                        if g == self.attention_group:
                            if kind_p != "attn":
                                raise RuntimeError("QWEN36_KV_HOST_TIER: attention load from a GDN slot")
                            self.load_block(data, b)
                            moved += self.block_bytes
                            self.stats["attn_loaded"] += 1
                        elif g in self.mamba_groups:
                            if kind_p != "gdn" or data.group != g:
                                raise RuntimeError("QWEN36_KV_HOST_TIER: GDN load from a foreign slot")
                            self.prefix_cache.adopt(int(b), data)
                            self.stats["gdn_loaded"] += 1
                        else:
                            raise RuntimeError(f"QWEN36_KV_HOST_TIER: unknown group {g}")
                if k != len(slots):
                    raise RuntimeError("QWEN36_KV_HOST_TIER: load spec block/slot count mismatch")
                self.stats["load_jobs"] += 1
                self.stats["load_s"] += time.perf_counter() - t0
                self.stats["bytes_loaded"] += moved
            w.finished.append(TransferResult(job_id=job_id, success=True, transfer_size=moved or None,
                                             transfer_time=(time.perf_counter() - t0) if moved else None))
        now = time.monotonic()
        if now - getattr(self, "_last_log", 0.0) >= 60.0:
            self._last_log = now
            st = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.stats.items()}
            logger.info(f"QWEN36_KV_HOST_TIER stats: {st} host_slots={len(self.slots)}")
        return len(jobs)

    # ---- boot self-test: bit-exact round trip + a must-differ branch ----
    def selftest(self) -> dict:
        """Write a pattern into the two highest blocks (the pool is empty at boot), store A, load it into B, store B:
        every cache's bytes must be identical (raw packed bfp8/bfp4 HostBuffer bytes, both cards); a second, different
        pattern loaded into B must DIFFER from A. QWEN36_KV_HOST_TIER_MUSTFAIL=1 loads A's copy shifted by one cache
        (layer l gets layer l+1's K/V), which the identity check must refuse."""
        ttnn, torch = self.ttnn, self.torch
        a, b = self.nvb - 1, self.nvb - 2
        g = torch.Generator().manual_seed(20261026)
        mapper = self._shard

        def fill(block, seed):
            g.manual_seed(seed)
            self.ttnn.copy_host_to_device_tensor(self._host_i32([block], shape=(1, 1)), self.pt)
            for c in self.flat:
                x = torch.randn(1, 2 * self.nkv, self.bs, self.hd, generator=g).to(torch.bfloat16)
                h = ttnn.from_torch(x, dtype=c.dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
                ttnn.copy_host_to_device_tensor(h, self.staging[c.dtype])
                ttnn.experimental.paged_fill_cache(c, self.staging[c.dtype], self.pt, batch_idx=0)
            ttnn.synchronize_device(self.mesh)

        def raw(hosts):
            self.drain()
            if self.staging_on:  # slot payloads are per-card byte copies already
                return [x.numpy().tobytes() for x in hosts]
            out = []
            for h in hosts:
                hb = h.host_buffer()
                for col in range(2):
                    sh = hb.get_shard(ttnn.MeshCoordinate(0, col))
                    out.append(torch.from_dlpack(sh).contiguous().view(torch.uint8).numpy().tobytes())
            return out

        t0 = time.perf_counter()
        fill(a, 1)
        ha = self.store_block(a)
        mustfail = os.environ.get(ENV_MUSTFAIL, "0") == "1"
        sh = 4 if self.staging_on else 2  # one layer pair (K,V): 2 caches, x2 card shards when staged
        src = (ha[sh:] + ha[:sh]) if mustfail else ha  # shift by one layer pair (K,V) under the must-fail
        if mustfail and any((x.numel() != y.numel()) if self.staging_on else (x.dtype != y.dtype)
                            for x, y in zip(src, ha)):
            raise RuntimeError("must-fail shift broke dtype pairing")
        self.load_block(src, b)
        hb_ = self.store_block(b)
        ra, rb = raw(ha), raw(hb_)
        exact = len(ra) == len(rb) == 2 * len(self.flat) and all(x == y for x, y in zip(ra, rb))
        fill(b, 2)
        rd = raw(self.store_block(b))
        differs = any(x != y for x, y in zip(ra, rd))
        n_bytes = sum(len(x) for x in ra)
        # The served store path (async): back-to-back non-blocking stores through the same device outputs, the first
        # into reused host buffers. After one drain each copy must equal its synchronous reference: a later slice into
        # an output must not overtake the D2H still reading it, and a reused host buffer must be fully rewritten.
        async_ok = None
        if self.async_store:
            # Staged: 2 x STAGING_SETS + 1 back-to-back stores wrap the ring twice (each wrap flushes in flight).
            n = 2 * STAGING_SETS + 1 if self.staging_on else 2
            outs = [self.store_block(a if i % 2 == 0 else b, dst=(hb_ if i == 0 else None), sync=False)
                    for i in range(n)]
            self.drain()
            async_ok = all(raw(o) == (ra if i % 2 == 0 else rd) for i, o in enumerate(outs))
        res = {"exact": exact, "mustdiffer_differs": differs, "async_store_exact": async_ok, "caches": len(self.flat),
               "bytes_per_block": n_bytes, "blocks": [a, b], "mustfail": mustfail,
               "s": round(time.perf_counter() - t0, 3)}
        if not (exact and differs and async_ok is not False):
            raise RuntimeError(f"QWEN36_KV_HOST_TIER self-test REFUSED: {res}")
        return res


def _worker() -> TTHostTierWorker:
    from vllm.distributed.kv_transfer import get_kv_transfer_group

    w = get_kv_transfer_group().connector_worker.worker
    if not isinstance(w, TTHostTierWorker):
        raise RuntimeError("QWEN36_KV_HOST_TIER: connector worker is not the TT host tier")
    return w


def install(backend: TierBackend) -> None:
    global _BACKEND
    _BACKEND = backend
