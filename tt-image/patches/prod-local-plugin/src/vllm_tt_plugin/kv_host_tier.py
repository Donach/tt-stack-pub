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

import json
import os
import re
import shutil
import tempfile
import threading
import time
import zlib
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
# Durable prefix cache on local SSD (docs/KV-HOST-TIER.md): when DISK_DIR is set, a graceful shutdown writes the
# most-recently-used host-tier chunks to SSD in one atomic snapshot, and the next boot loads that snapshot back into
# the host tier before the first request. No writes happen while serving (wear is one bounded write per stop).
ENV_DISK_DIR = "QWEN36_KV_HOST_TIER_DISK_DIR"
ENV_DISK_GIB = "QWEN36_KV_HOST_TIER_DISK_GIB"
ENV_DISK_SAVE_S = "QWEN36_KV_HOST_TIER_DISK_SAVE_S"
DISK_SCHEMA = 1
DISK_FORMAT = "vllm-tt-plugin-qwen36-host-tier-disk"
DEFAULT_DISK_GIB = 8.0
DEFAULT_DISK_SAVE_S = 30.0
STORE_SKIPPED = "vllm:kv_offload_store_skipped_mismatch"
CONNECTOR = "TTHostTierConnector"
MODULE = "vllm_tt_plugin.kv_host_tier"

# The runner's TierBackend, set once the KV caches exist (worker process only).
_BACKEND: "TierBackend | None" = None
# The scheduler's OffloadingManager, set when the scheduler builds it (same process in the TT uniproc executor).
_MANAGER: Any = None
# Worker-validated snapshot waiting for the scheduler manager to restore its keys/slots (same process).
_DISK_LOAD: dict | None = None
# Lazily imported Checkpoint factory (tests can inject one without importing the model package).
_CHECKPOINT_CLS: Any = None
_GEN_RE = re.compile(r"^[A-Za-z0-9T_.-]+$")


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
        global _MANAGER
        if self._manager is None:
            from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager

            self._manager = CPUOffloadingManager(
                num_blocks=self.num_blocks,
                cache_policy=self.extra_config.get("eviction_policy", "lru"),
                enable_events=self.kv_events_config.enable_kv_cache_events,
            )
            _restore_manager_snapshot(self._manager)
            _install_chain_tracker(self._manager)
            _MANAGER = self._manager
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
        # QWEN36_KV_HOST_TIER_DISK_DIR: identity/slot state is filled by enable_disk_cache() once the runner has
        # checked the KV geometry; load_disk=None means the feature is off.
        self.disk_identity: dict | None = None
        self.disk_dir: str | None = None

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


# ---------------------------------------------------------------------------------------------------------------
# Durable host-tier snapshot on local SSD (QWEN36_KV_HOST_TIER_DISK_DIR)
# ---------------------------------------------------------------------------------------------------------------
#
# The host tier is a RAM LRU: stopping the server loses every cached prefix. When DISK_DIR is set, a graceful stop
# writes the most-recently-used complete prefix chains to one atomic snapshot under DISK_DIR, bounded by DISK_GIB and
# DISK_SAVE_S; the next boot loads the snapshot back into the host tier before the first request. Nothing is written
# while serving: SSD wear is one bounded sequential write per stop (plus a tiny CURRENT pointer).
#
# A key is `block_hash (bytes) + group_idx (u32 big-endian)`, and all groups of one 2048-token chunk share the same
# block_hash. The manager subclass/tracker records parent links from the scheduler's per-group touch lists, so a saved
# chunk always comes with its ancestors: a hit after restart needs attention chunks 0..k and the GDN state at k, never
# a dangling suffix that `_maximal_prefix_lookup` cannot reach from chunk 0.

def disk_config() -> dict | None:
    """Return {'dir','gib','save_s'} when durable disk snapshots are configured, else None."""
    directory = os.environ.get(ENV_DISK_DIR, "").strip()
    if not directory:
        return None
    try:
        gib = float(os.environ.get(ENV_DISK_GIB, "") or DEFAULT_DISK_GIB)
    except ValueError as e:
        raise ValueError(f"{ENV_DISK_GIB} must be a positive number of GiB") from e
    if gib <= 0:
        raise ValueError(f"{ENV_DISK_GIB} must be > 0 (got {gib:g})")
    try:
        save_s = float(os.environ.get(ENV_DISK_SAVE_S, "") or DEFAULT_DISK_SAVE_S)
    except ValueError as e:
        raise ValueError(f"{ENV_DISK_SAVE_S} must be a positive number of seconds") from e
    if save_s <= 0:
        raise ValueError(f"{ENV_DISK_SAVE_S} must be > 0 (got {save_s:g})")
    return {"dir": directory, "gib": gib, "save_s": save_s}


def _jsonable_model_name(value):
    if isinstance(value, (list, tuple)):
        return [str(x) for x in value]
    return None if value is None else str(value)


def _disk_prefix_seed(directory: str) -> str:
    """Reuse the on-disk prefix namespace unless the launcher supplied a vLLM seed."""
    configured = os.environ.get("PYTHONHASHSEED")
    if configured not in (None, "random"):
        return configured
    os.makedirs(directory, exist_ok=True)
    seed_path = os.path.join(directory, "PREFIX_HASH_SEED")
    if not os.path.exists(seed_path):
        with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as out:
            staged = out.name
            out.write(str(int.from_bytes(os.urandom(4), "big") or 1) + "\n")
            out.flush()
            os.fsync(out.fileno())
        try:
            os.link(staged, seed_path)
            _fsync_dir(directory)
        except FileExistsError:
            pass  # Another initializer published the namespace first.
        finally:
            os.unlink(staged)
    with open(seed_path) as f:
        seed = f.read(16).strip()
    if not seed.isascii() or not seed.isdecimal() or not 0 < int(seed) < (1 << 32):
        raise ValueError("invalid SSD prefix hash seed")
    return seed


def build_disk_identity(vllm_config, backend) -> dict:
    """Cache identity: a snapshot from a different model, geometry or KV/state dtype is ignored, never loaded."""
    mc = getattr(vllm_config, "model_config", None)
    model = getattr(mc, "model", None) or os.environ.get("HF_MODEL")
    served = getattr(mc, "served_model_name", None) or model
    groups = getattr(getattr(backend, "prefix_cache", None), "groups", {}) or {}
    cache_dtypes = [str(c.dtype) for c in list(getattr(backend, "flat", []))]
    env_names = (
        "HF_MODEL", "QWEN36_KV_DTYPE", "QWEN_SDPA_BF8", "QWEN35_GDN_STATE_BF16", "QWEN35_GDN_DECODE_BF16",
        "QWEN36_ATTN_GDN_BF4", "QWEN36_MLP_DOWN_BF4", "QWEN36_GDN_AB_PAD", "QWEN36_BFP4_PACKED",
    )
    return {
        "model": _jsonable_model_name(model),
        "served_name": _jsonable_model_name(served),
        "prefix_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "prefix_hash_algo": getattr(getattr(vllm_config, "cache_config", None), "prefix_caching_hash_algo", None),
        "attention_group": int(backend.attention_group),
        "mamba_groups": sorted(int(g) for g in backend.mamba_groups),
        "block_size": int(backend.bs),
        "geometry": {
            "cache_blocks": int(backend.nb),
            "num_kv_heads": int(backend.nkv),
            "head_dim": int(backend.hd),
            "num_vllm_blocks": int(backend.nvb),
            "num_caches": len(cache_dtypes),
            "cache_dtypes": cache_dtypes,
            "attention_block_bytes": int(getattr(backend, "block_bytes", 0)),
        },
        "group_layers": {str(int(g)): len(v) for g, v in sorted(groups.items(), key=lambda kv: int(kv[0]))},
        "env": {k: os.environ.get(k, "") for k in env_names},
    }


def _is_torch_tensor(value) -> bool:
    return type(value).__module__.split(".")[0] == "torch" and hasattr(value, "dtype") and hasattr(value, "shape")


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


def _torch_raw_view(tensor):
    """-> (contiguous uint8 memoryview, dtype name, shape list) without a host copy where possible."""
    import torch

    t = tensor.detach().cpu()
    if not t.is_contiguous():
        t = t.contiguous()
    dtype = str(t.dtype).split(".")[-1]
    shape = [int(x) for x in t.shape]
    if t.numel() == 0:
        return memoryview(b""), dtype, shape
    u8 = t.reshape(-1).view(torch.uint8)
    arr = u8.numpy()
    return memoryview(arr), dtype, shape


def _value_nbytes(value) -> int:
    if _is_torch_tensor(value):
        return int(value.numel()) * int(value.element_size())
    if isinstance(value, (bytes, bytearray, memoryview)):
        return len(value)
    if isinstance(value, (tuple, list)):
        return sum(_value_nbytes(v) for v in value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return 0
    raise TypeError(f"cannot size {type(value).__name__} for the disk snapshot")


class _PayloadWriter:
    def __init__(self, fh):
        self.fh = fh
        self.offset = 0
        self.crc = 0

    def write_bytes(self, data) -> tuple[int, int]:
        if not isinstance(data, memoryview):
            data = memoryview(data)
        if data.format != "B":
            data = data.cast("B")
        off, n = self.offset, data.nbytes
        self.crc = zlib.crc32(data, self.crc)
        done = 0
        while done < n:
            k = self.fh.write(data[done:])
            if not k:
                raise OSError("short write to disk snapshot payload")
            done += k
        self.offset += n
        return off, n


class _PayloadReader:
    def __init__(self, fh, size: int):
        self.fh = fh
        self.size = int(size)
        self.crc = 0

    def read_at(self, off: int, n: int) -> bytes:
        off, n = int(off), int(n)
        if off < 0 or n < 0 or off + n > self.size:
            raise ValueError(f"disk snapshot payload range [{off},{off + n}) outside {self.size} bytes")
        self.fh.seek(off)
        chunks = []
        left = n
        while left > 0:
            part = self.fh.read(left)
            if not part:
                raise EOFError(f"disk snapshot payload truncated at {self.size - left}/{self.size} bytes")
            chunks.append(part)
            left -= len(part)
        data = b"".join(chunks)
        self.crc = zlib.crc32(data, self.crc)
        return data


def _encode_value(writer: _PayloadWriter, value) -> dict:
    if _is_torch_tensor(value):
        raw, dtype, shape = _torch_raw_view(value)
        off, n = writer.write_bytes(raw)
        return {"t": "torch", "dtype": dtype, "shape": shape, "off": off, "n": n}
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        off, n = writer.write_bytes(raw)
        return {"t": "bytes", "off": off, "n": n}
    if isinstance(value, (tuple, list)):
        return {"t": "tuple" if isinstance(value, tuple) else "list",
                "items": [_encode_value(writer, v) for v in value]}
    if value is None or isinstance(value, (bool, int, float, str)):
        return {"t": "json", "v": value}
    raise TypeError(f"cannot serialize {type(value).__name__} into the disk snapshot")


def _decode_value(reader: _PayloadReader, desc: dict):
    if not isinstance(desc, dict):
        raise ValueError("disk snapshot value descriptor is not an object")
    kind = desc.get("t")
    if kind == "bytes":
        return reader.read_at(desc["off"], desc["n"])
    if kind == "torch":
        import torch

        raw = bytearray(reader.read_at(desc["off"], desc["n"]))
        dtype_name = str(desc["dtype"])
        dtype = getattr(torch, dtype_name, None)
        if dtype is None:
            raise ValueError(f"unknown torch dtype {dtype_name!r} in disk snapshot")
        shape = tuple(int(x) for x in desc["shape"])
        itemsize = int(torch.empty((), dtype=dtype).element_size())
        numel = 1
        for x in shape:
            numel *= x
        if len(raw) != numel * itemsize:
            raise ValueError(f"tensor byte size {len(raw)} != shape {shape} x {dtype_name} ({numel * itemsize})")
        if numel == 0:
            return torch.empty(shape, dtype=dtype)
        # clone(): torch.frombuffer's tensor aliases `raw`; the snapshot reader closes/releases the buffer immediately
        return torch.frombuffer(raw, dtype=torch.uint8).view(dtype).reshape(shape).clone()
    if kind in ("tuple", "list"):
        seq = [_decode_value(reader, item) for item in desc.get("items") or ()]
        return tuple(seq) if kind == "tuple" else seq
    if kind == "json":
        return desc.get("v")
    raise ValueError(f"unknown disk snapshot value type {kind!r}")


def _payload_size(payload) -> int:
    if not isinstance(payload, tuple) or len(payload) != 2:
        raise TypeError("host slot payload is not a (kind, data) pair")
    kind, data = payload
    if kind == "attn":
        return _value_nbytes(data)
    if kind == "gdn":
        return _value_nbytes(data.state)
    raise TypeError(f"unknown host slot payload kind {kind!r}")


def _encode_slot_payload(writer: _PayloadWriter, payload) -> dict:
    if not isinstance(payload, tuple) or len(payload) != 2:
        raise TypeError("host slot payload is not a (kind, data) pair")
    kind, data = payload
    off0 = writer.offset
    if kind == "attn":
        tree = _encode_value(writer, data)
        return {"kind": "attn", "value": tree, "size": writer.offset - off0}
    if kind == "gdn":
        tree = _encode_value(writer, data.state)
        return {"kind": "gdn", "group": int(data.group), "end": int(data.end), "value": tree,
                "size": writer.offset - off0}
    raise TypeError(f"unknown host slot payload kind {kind!r}")


def _checkpoint_class():
    global _CHECKPOINT_CLS
    if _CHECKPOINT_CLS is None:
        from vllm_tt_plugin.qwen36_prefix_cache import Checkpoint

        _CHECKPOINT_CLS = Checkpoint
    return _CHECKPOINT_CLS


def _gdn_expected_layers(backend, group: int):
    """Expected per-layer (rec_shape, rec_dtype, conv_shape, conv_dtype, K) for one GDN group, or None."""
    if not hasattr(backend, "_gdn_expected_cache"):
        try:
            import torch
            import ttnn

            tt = backend.model.model[0]
            dns = [l.attention for l in tt.layers if not l.is_full_attention]
            mesh = getattr(backend, "mesh", None)
            ndev = int(getattr(tt, "num_devices", None) or (mesh.get_num_devices() if mesh is not None else 2))
            dmap = {}
            for name, td in (("float32", torch.float32), ("bfloat16", torch.bfloat16),
                             ("float16", torch.float16), ("bfloat8_b", None), ("bfloat4_b", None)):
                dt = getattr(ttnn, name, None)
                if dt is not None and td is not None:
                    dmap[dt] = td
            expected = []
            for dn in dns:
                rec_dtype = dmap.get(dn.rec_state.dtype)
                conv_dtype = dmap.get(dn.conv_states[0].dtype)
                expected.append(((ndev, int(dn.Nv), int(dn.Dk), int(dn.Dv)), rec_dtype,
                                 (ndev, 1, int(dn.qkv_dim_tp)), conv_dtype, int(dn.K)))
            backend._gdn_expected_cache = expected
        except Exception:
            backend._gdn_expected_cache = False
    expected = backend._gdn_expected_cache
    if not expected:
        return None
    pc = getattr(backend, "prefix_cache", None)
    groups = getattr(pc, "groups", {}) or {}
    indices = groups.get(group)
    if indices is None or any(int(i) < 0 or int(i) >= len(expected) for i in indices):
        return None
    return [expected[int(i)] for i in indices]


def _validate_attn_payload(backend, value) -> None:
    if not isinstance(value, list):
        raise ValueError("attention payload is not a list of per-card byte tensors")
    if not getattr(backend, "staging_on", False):
        raise ValueError("disk snapshot needs the staging ring")
    ring_views = getattr(backend, "ring_views", None)
    template = ring_views[0] if ring_views else None
    if template is None:
        return
    if len(value) != len(template):
        raise ValueError(f"attention payload has {len(value)} shards, expected {len(template)}")
    if not _torch_available():
        return
    for i, (v, ref) in enumerate(zip(value, template)):
        if not _is_torch_tensor(v) or v.device.type != "cpu":
            raise ValueError(f"attention shard {i} is not a CPU torch tensor")
        if tuple(v.shape) != tuple(ref.shape) or v.dtype != ref.dtype:
            raise ValueError(f"attention shard {i} shape/dtype {tuple(v.shape)}/{v.dtype} != "
                             f"{tuple(ref.shape)}/{ref.dtype}")


def _validate_gdn_checkpoint(backend, checkpoint, group: int) -> None:
    pc = getattr(backend, "prefix_cache", None)
    if pc is None:
        raise ValueError("GDN payload without a prefix cache")
    if int(getattr(checkpoint, "group", -1)) != int(group):
        raise ValueError("GDN checkpoint group does not match its key")
    end = int(getattr(checkpoint, "end", -1))
    block_size = int(getattr(pc, "block_size", 2048))
    if end <= 0 or end % block_size:
        raise ValueError(f"GDN checkpoint end {end} is not on the {block_size}-token block grid")
    state = getattr(checkpoint, "state", None)
    if not isinstance(state, (tuple, list)):
        raise ValueError("GDN checkpoint state is not a tuple/list")
    indices = (getattr(pc, "groups", {}) or {}).get(group)
    if indices is None or len(state) != len(indices):
        raise ValueError(f"GDN checkpoint has {len(state) if hasattr(state, '__len__') else '?'} layers, "
                         f"expected {len(indices) if indices is not None else '?'}")
    if not _torch_available():
        return
    expected = _gdn_expected_layers(backend, group)
    for li, layer_state in enumerate(state):
        if not isinstance(layer_state, (tuple, list)) or len(layer_state) != 2:
            raise ValueError(f"GDN layer {li} state is not (rec, convs)")
        rec, convs = layer_state
        if not _is_torch_tensor(rec) or rec.device.type != "cpu":
            raise ValueError(f"GDN layer {li} rec is not a CPU torch tensor")
        if not isinstance(convs, (list, tuple)) or not convs:
            raise ValueError(f"GDN layer {li} conv state is not a non-empty list")
        if any(not _is_torch_tensor(c) or c.device.type != "cpu" for c in convs):
            raise ValueError(f"GDN layer {li} conv tensor is not a CPU torch tensor")
        if expected is not None:
            rec_shape, rec_dtype, conv_shape, conv_dtype, k = expected[li]
            if tuple(rec.shape) != rec_shape or rec.dtype != rec_dtype:
                raise ValueError(f"GDN layer {li} rec {tuple(rec.shape)}/{rec.dtype} != {rec_shape}/{rec_dtype}")
            if len(convs) != k:
                raise ValueError(f"GDN layer {li} has {len(convs)} conv tensors, expected {k}")
            if any(tuple(c.shape) != conv_shape or c.dtype != conv_dtype for c in convs):
                raise ValueError(f"GDN layer {li} conv shape/dtype mismatch")


def _install_chain_tracker(manager) -> None:
    """Record block_hash parent links from the scheduler's ordered group-key lists (touch)."""
    if getattr(manager, "_tt_chain_tracker", False):
        return
    parents = getattr(manager, "_parents", None)
    if not isinstance(parents, dict):
        parents = {}
    manager._parents = parents
    orig_touch = manager.touch

    def touch(keys, req_context):
        orig_touch(keys, req_context)
        _record_chain(parents, keys)

    manager.touch = touch
    manager._tt_chain_tracker = True


def _record_chain(parents: dict, keys) -> None:
    prev = None
    for key in keys or ():
        try:
            kb = bytes(key)
        except Exception:
            continue
        if len(kb) <= 4:
            continue
        block_hash = kb[:-4]
        if prev is not None and block_hash != prev:
            parents.setdefault(block_hash, prev)
        prev = block_hash


def _discard_disk_load(info: dict | None) -> None:
    global _DISK_LOAD
    backend = info.get("backend") if isinstance(info, dict) else None
    if backend is not None:
        try:
            backend.slots = {}
        except Exception:
            pass
    _DISK_LOAD = None


def _restore_manager_snapshot(manager) -> bool:
    info = _DISK_LOAD
    if not info or not info.get("ok"):
        return False
    if getattr(manager, "_tt_disk_restored", False):
        return True
    try:
        manifest = info["manifest"]
        entries = manifest.get("entries") or []
        n = len(entries)
        if n <= 0 or n != int(manifest.get("num_slots", -1)):
            raise ValueError("snapshot entry/slot count mismatch")
        if n > int(getattr(manager, "_num_blocks", 0)):
            raise ValueError(f"snapshot has {n} keys, current host tier capacity is {manager._num_blocks}")
        policy = getattr(manager, "_policy", None)
        if policy is None or not hasattr(policy, "evictable_blocks"):
            raise ValueError("host tier cache policy is not the LRU policy required by disk snapshots")
        if getattr(policy, "blocks", {}) or getattr(policy, "evictable_blocks", {}):
            raise ValueError("manager policy is not empty at restore")
        from vllm.v1.kv_offload.cpu.policies.base import BlockStatus

        keys = []
        blocks_by_key = {}
        seen_slots = set()
        for i, entry in enumerate(entries):
            key = bytes.fromhex(str(entry["key"]))
            if len(key) <= 4:
                raise ValueError("snapshot key too short")
            slot = int(entry["slot"])
            group = int(entry["group"])
            if group != int.from_bytes(key[-4:], "big"):
                raise ValueError("snapshot key/group mismatch")
            if slot != i or slot in seen_slots:
                raise ValueError("snapshot slots are not compact and unique")
            if key in blocks_by_key:
                raise ValueError("duplicate key in snapshot")
            seen_slots.add(slot)
            block = BlockStatus(slot)
            block.ref_cnt = 0  # ready, evictable
            blocks_by_key[key] = block
            keys.append(key)
        for key in keys:
            policy.insert(key, blocks_by_key[key])
        manager._num_allocated_blocks = n
        manager._free_list = []
        manager._num_evictable_cache_blocks = n
        manager._num_write_pending_blocks = 0
        manager._parents = {bytes.fromhex(h): (bytes.fromhex(p) if p else None)
                            for h, p in (manifest.get("parents") or {}).items()}
        _install_chain_tracker(manager)
        manager._tt_disk_restored = True
        info["manager_restored"] = True
        logger.info("QWEN36_KV_HOST_TIER disk snapshot restored: %d keys (%d chunks) from %s, payload %.1f MiB",
                    n, len(manifest.get("parents") or {}), info.get("gen"), float(manifest.get("payload_size", 0)) / 2**20)
        return True
    except Exception as e:
        logger.warning("QWEN36_KV_HOST_TIER disk snapshot manager restore FAILED (%s): ignoring snapshot", e)
        try:
            policy = getattr(manager, "_policy", None)
            if policy is not None and hasattr(policy, "clear"):
                policy.clear()
            manager._num_allocated_blocks = 0
            manager._free_list = []
            manager._num_evictable_cache_blocks = 0
            manager._num_write_pending_blocks = 0
        except Exception:
            pass
        _discard_disk_load(info)
        return False


def _read_current_manifest(base: str):
    current_path = os.path.join(base, "CURRENT")
    if not os.path.isfile(current_path):
        return None
    with open(current_path) as f:
        gen = f.read().strip()
    if not gen or not _GEN_RE.match(gen):
        raise ValueError(f"invalid CURRENT pointer {gen!r}")
    gen_dir = os.path.join(base, gen)
    manifest_path = os.path.join(gen_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise ValueError(f"CURRENT points to missing manifest {manifest_path}")
    with open(manifest_path) as f:
        manifest = json.load(f)
    return gen, gen_dir, manifest


def _restore_worker_disk(backend, cfg: dict, identity: dict) -> bool:
    global _DISK_LOAD
    t0 = time.perf_counter()
    found = _read_current_manifest(cfg["dir"])
    if found is None:
        return False
    gen, gen_dir, manifest = found
    if manifest.get("schema") != DISK_SCHEMA or manifest.get("format") != DISK_FORMAT:
        raise ValueError(f"unsupported snapshot schema/format {manifest.get('schema')}/{manifest.get('format')}")
    if manifest.get("identity") != identity:
        logger.warning("QWEN36_KV_HOST_TIER disk snapshot identity mismatch at %s; ignoring snapshot "
                       "(model/geometry/KV dtype changed)", cfg["dir"])
        return False
    entries = manifest.get("entries") or []
    num_slots = int(manifest.get("num_slots", -1))
    if num_slots <= 0 or len(entries) != num_slots:
        raise ValueError("snapshot entry/slot count mismatch")
    try:
        max_keys = int(host_gib() * (1 << 30)) // ATTN_KEY_BYTES
    except Exception:
        max_keys = None
    if max_keys is not None and num_slots > max_keys:
        raise ValueError(f"snapshot has {num_slots} keys, host tier holds {max_keys}")
    payload_path = os.path.join(gen_dir, "payload.bin")
    if not os.path.isfile(payload_path):
        raise ValueError(f"missing snapshot payload {payload_path}")
    payload_size = os.path.getsize(payload_path)
    if payload_size != int(manifest.get("payload_size", -1)):
        raise ValueError(f"snapshot payload size {payload_size} != manifest {manifest.get('payload_size')}")
    new_slots = {}
    seen_keys = set()
    with open(payload_path, "rb", buffering=1024 * 1024) as fh:
        reader = _PayloadReader(fh, payload_size)
        for i, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise ValueError("snapshot entry is not an object")
            key = bytes.fromhex(str(entry["key"]))
            if len(key) <= 4 or key in seen_keys:
                raise ValueError("invalid or duplicate snapshot key")
            seen_keys.add(key)
            slot = int(entry["slot"])
            group = int(entry["group"])
            if slot != i:
                raise ValueError("snapshot slots are not compact and ordered")
            if group != int.from_bytes(key[-4:], "big"):
                raise ValueError("snapshot key/group mismatch")
            kind = entry.get("kind")
            raw = _decode_value(reader, entry["value"])
            if kind == "attn":
                if group != int(backend.attention_group):
                    raise ValueError(f"attention key group {group} != {backend.attention_group}")
                _validate_attn_payload(backend, raw)
                payload = ("attn", raw)
            elif kind == "gdn":
                if group not in backend.mamba_groups:
                    raise ValueError(f"GDN key group {group} not in {sorted(backend.mamba_groups)}")
                end = int(entry["end"])
                if not isinstance(raw, (tuple, list)):
                    raise ValueError("GDN checkpoint state is not a tuple/list")
                cp_cls = _checkpoint_class()
                checkpoint = cp_cls(group, end, tuple(raw) if not isinstance(raw, tuple) else raw)
                _validate_gdn_checkpoint(backend, checkpoint, group)
                payload = ("gdn", checkpoint)
            else:
                raise ValueError(f"unknown snapshot entry kind {kind!r}")
            new_slots[slot] = payload
        # CRC over the payload file in file order (entry decode order can differ from write order).
        fh.seek(0)
        file_crc = 0
        while True:
            part = fh.read(8 * 1024 * 1024)
            if not part:
                break
            file_crc = zlib.crc32(part, file_crc)
    if "payload_crc32" not in manifest or (file_crc & 0xFFFFFFFF) != int(manifest["payload_crc32"]):
        raise ValueError(f"disk snapshot payload CRC32 mismatch (manifest {manifest.get('payload_crc32')!r}, "
                         f"read {file_crc & 0xFFFFFFFF:#010x})")
    backend.slots = new_slots
    _DISK_LOAD = {"dir": cfg["dir"], "gen": gen, "manifest": manifest, "payload_path": payload_path,
                  "backend": backend, "ok": True}
    logger.info("QWEN36_KV_HOST_TIER disk snapshot loaded: dir=%s gen=%s keys=%d payload=%.1f MiB in %.2fs",
                cfg["dir"], gen, len(new_slots), payload_size / 2**20, time.perf_counter() - t0)
    return True


def enable_disk_cache(backend, vllm_config) -> dict | None:
    """QWEN36_KV_HOST_TIER_DISK_DIR: attach the boot identity and restore any compatible SSD snapshot."""
    global _DISK_LOAD
    cfg = disk_config()
    if cfg is None:
        return None
    if not getattr(backend, "staging_on", False):
        logger.warning("QWEN36_KV_HOST_TIER disk cache DISABLED: %s=1 is required for the staging slot layout",
                       ENV_STAGING)
        return None
    try:
        # EngineCore initializes its block hasher after worker cache setup.
        # vLLM reads this env var at that point. Python's own hash seed was
        # already initialized at process startup and is unaffected here.
        os.environ["PYTHONHASHSEED"] = _disk_prefix_seed(cfg["dir"])
    except (OSError, ValueError) as e:
        logger.warning("QWEN36_KV_HOST_TIER disk cache DISABLED: cannot initialize prefix namespace (%s)", e)
        return None
    identity = build_disk_identity(vllm_config, backend)
    backend.disk_identity = identity
    backend.disk_dir = cfg["dir"]
    logger.info("QWEN36_KV_HOST_TIER disk cache engaged: dir=%s budget_gib=%g save_timeout_s=%g "
                "(writes only on graceful shutdown; restored at boot)", cfg["dir"], cfg["gib"], cfg["save_s"])
    _DISK_LOAD = None
    try:
        ok = _restore_worker_disk(backend, cfg, identity)
    except Exception as e:
        logger.warning("QWEN36_KV_HOST_TIER disk snapshot load FAILED (%s: %s): continuing with an empty host tier",
                       type(e).__name__, e)
        _DISK_LOAD = None
        ok = False
    if not ok:
        logger.info("QWEN36_KV_HOST_TIER disk cache: no usable snapshot at %s (fresh host tier)", cfg["dir"])
    return cfg


def _collect_disk_candidates(backend, manager):
    policy = manager._policy
    blocks = getattr(policy, "blocks", {})
    evictable = list(getattr(policy, "evictable_blocks", {}).keys())
    seen = set(evictable)
    ordered = evictable + [k for k in blocks.keys() if k not in seen]
    parents = getattr(manager, "_parents", None)
    if not isinstance(parents, dict):
        parents = {}
    infos = []
    for rank, key in enumerate(ordered):
        try:
            key = bytes(key)
        except Exception:
            continue
        if len(key) <= 4:
            continue
        block = blocks.get(key)
        if block is None:
            continue
        if int(getattr(block, "ref_cnt", 0)) < 0:  # write pending -> not loadable yet
            continue
        slot = int(block.block_id)
        payload = backend.slots.get(slot)
        if payload is None:
            continue
        try:
            kind, data = payload
        except Exception:
            continue
        group = int.from_bytes(key[-4:], "big")
        block_hash = key[:-4]
        if kind == "attn":
            if group != int(backend.attention_group):
                logger.warning("QWEN36_KV_HOST_TIER disk save: attention key group %d != %d (skip)",
                               group, backend.attention_group)
                continue
        elif kind == "gdn":
            if group not in backend.mamba_groups or int(getattr(data, "group", -1)) != group:
                logger.warning("QWEN36_KV_HOST_TIER disk save: GDN key group %d / slot group %r mismatch (skip)",
                               group, getattr(data, "group", None))
                continue
        else:
            continue
        try:
            size = _payload_size(payload)
        except Exception as e:
            logger.warning("QWEN36_KV_HOST_TIER disk save: cannot size slot %d (%s); skipping key", slot, e)
            continue
        infos.append({"key": key, "block_hash": block_hash, "group": group, "rank": rank, "slot": slot,
                      "kind": kind, "payload": payload, "size": size})
    return infos, parents


def _select_disk_chunks(infos, parents: dict, attention_group: int, max_bytes: int):
    """Pick whole prefix chains, newest attention-key recency first, within max_bytes.

    Every picked chunk's ancestors are picked too (or the chunk is skipped): a snapshot whose keys cannot be reached
    from chunk 0 by vLLM's maximal-prefix lookup would save bytes and restore nothing.
    """
    by_hash: dict[bytes, list[dict]] = {}
    for info in infos:
        by_hash.setdefault(info["block_hash"], []).append(info)
    chunk_info = {}
    for block_hash, items in by_hash.items():
        attn = next((i for i in items if i["group"] == attention_group and i["kind"] == "attn"), None)
        if attn is None:
            continue  # GDN-only / attention-missing chunk cannot serve a full-attention hit
        chunk_info[block_hash] = {
            "items": items,
            "size": sum(int(i["size"]) for i in items),
            "rank": int(attn["rank"]),
        }
    parent_of = {}
    for k, v in (parents or {}).items():
        try:
            parent_of[bytes(k)] = bytes(v) if v is not None else None
        except Exception:
            continue
    candidates = sorted(chunk_info, key=lambda h: (-chunk_info[h]["rank"], h))
    selected: set[bytes] = set()
    used = 0
    for block_hash in candidates:
        if block_hash in selected:
            continue
        chain = []
        cur = block_hash
        seen = set()
        ok = True
        while cur is not None:
            if cur in seen or cur not in chunk_info:
                ok = False
                break
            seen.add(cur)
            chain.append(cur)
            cur = parent_of.get(cur)
        if not ok:
            continue
        bundle = [h for h in chain if h not in selected]
        cost = sum(chunk_info[h]["size"] for h in bundle)
        if used + cost > max_bytes:
            continue
        selected.update(bundle)
        used += cost
    return selected, chunk_info, used


def _fsync_dir(path: str) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_disk_snapshot(backend, manager=None) -> dict | None:
    """Write the most-recently-used complete prefix chains to SSD once, on graceful shutdown."""
    global _MANAGER
    cfg = disk_config()
    if cfg is None:
        return None
    if not getattr(backend, "staging_on", False):
        logger.warning("QWEN36_KV_HOST_TIER disk save skipped: the staging ring is required")
        return None
    mgr = manager if manager is not None else _MANAGER
    if mgr is None:
        logger.warning("QWEN36_KV_HOST_TIER disk save skipped: scheduler manager is not registered in this process")
        return None
    identity = getattr(backend, "disk_identity", None)
    if identity is None:
        return None
    t0 = time.perf_counter()
    try:
        backend.drain()
    except Exception as e:
        logger.warning("QWEN36_KV_HOST_TIER disk save skipped: host-tier drain failed (%s: %s)", type(e).__name__, e)
        return None
    max_bytes = int(float(cfg["gib"]) * (1 << 30))
    try:
        infos, parents = _collect_disk_candidates(backend, mgr)
    except Exception:
        logger.exception("QWEN36_KV_HOST_TIER disk save: candidate collection failed")
        return None
    if not infos:
        logger.info("QWEN36_KV_HOST_TIER disk save: host tier is empty; keeping any previous snapshot")
        return None
    selected, chunk_info, used = _select_disk_chunks(infos, parents, int(backend.attention_group), max_bytes)
    if not selected:
        logger.warning("QWEN36_KV_HOST_TIER disk save: no complete prefix chain fits in %.1f GiB; keeping previous snapshot",
                       cfg["gib"])
        return None
    base = cfg["dir"]
    os.makedirs(base, exist_ok=True)
    gen_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"-p{os.getpid()}-{time.time_ns() % 10**9}"
    tmp_name = f"gen-{gen_id}.tmp"
    final_name = f"gen-{gen_id}"
    tmp_dir = os.path.join(base, tmp_name)
    final_dir = os.path.join(base, final_name)
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir)
    payload_path = os.path.join(tmp_dir, "payload.bin")
    manifest_path = os.path.join(tmp_dir, "manifest.json")
    parent_of = {bytes(k): (bytes(v) if v is not None else None) for k, v in (parents or {}).items()}
    written = {}
    written_chunks = set()
    deadline = t0 + float(cfg["save_s"])
    try:
        with open(payload_path, "wb") as fh:
            writer = _PayloadWriter(fh)
            for block_hash in _write_order(selected, chunk_info, parent_of):
                if written_chunks and time.monotonic() > deadline:
                    logger.warning("QWEN36_KV_HOST_TIER disk save: %.1fs time budget reached after %d/%d chunks; "
                                   "publishing the complete prefix chains written so far",
                                   cfg["save_s"], len(written_chunks), len(selected))
                    break
                for info in sorted(chunk_info[block_hash]["items"], key=lambda i: i["rank"]):
                    meta = _encode_slot_payload(writer, info["payload"])
                    if meta["kind"] != info["kind"]:
                        raise RuntimeError("slot payload kind changed during save")
                    if meta["kind"] == "gdn" and int(meta["group"]) != int(info["group"]):
                        raise RuntimeError("GDN checkpoint group does not match its key")
                    entry = {**info, **meta}
                    written[info["key"]] = entry
                written_chunks.add(block_hash)
            payload_size = writer.offset
            fh.flush()
            os.fsync(fh.fileno())
        if not written:
            raise RuntimeError("no chunks written before the save deadline")
        items = sorted(written.values(), key=lambda i: i["rank"])
        entries = []
        for new_slot, info in enumerate(items):
            entry = {"key": info["key"].hex(), "slot": new_slot, "group": int(info["group"]),
                     "kind": info["kind"], "value": info["value"], "size": int(info["size"])}
            if info["kind"] == "gdn":
                entry["end"] = int(info["end"])
            entries.append(entry)
        parents_manifest = {}
        for block_hash in written_chunks:
            parent = parent_of.get(block_hash)
            parents_manifest[block_hash.hex()] = parent.hex() if parent in written_chunks else None
        manifest = {
            "schema": DISK_SCHEMA,
            "format": DISK_FORMAT,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "identity": identity,
            "num_slots": len(entries),
            "payload_size": int(payload_size),
            "entries": entries,
            "parents": parents_manifest,
        }
        manifest["payload_crc32"] = int(writer.crc & 0xFFFFFFFF)
        with open(manifest_path, "w") as mf:
            json.dump(manifest, mf, separators=(",", ":"), sort_keys=True)
            mf.flush()
            os.fsync(mf.fileno())
        if os.path.exists(final_dir):
            shutil.rmtree(final_dir, ignore_errors=True)
        os.rename(tmp_dir, final_dir)
        _fsync_dir(base)
        cur_tmp = os.path.join(base, f".CURRENT.{os.getpid()}.tmp")
        with open(cur_tmp, "w") as cf:
            cf.write(final_name + "\n")
            cf.flush()
            os.fsync(cf.fileno())
        os.replace(cur_tmp, os.path.join(base, "CURRENT"))
        _fsync_dir(base)
        for name in os.listdir(base):
            if name in (final_name, "CURRENT"):
                continue
            if name.startswith("gen-"):
                shutil.rmtree(os.path.join(base, name), ignore_errors=True)
        elapsed = time.perf_counter() - t0
        truncated = len(written_chunks) < len(selected)
        logger.info("QWEN36_KV_HOST_TIER disk snapshot saved: dir=%s gen=%s chunks=%d keys=%d payload=%.1f MiB "
                    "in %.2fs%s", base, final_name, len(written_chunks), len(entries), payload_size / 2**20,
                    elapsed, " (time budget reached)" if truncated else "")
        return {"dir": base, "gen": final_name, "chunks": len(written_chunks), "keys": len(entries),
                "payload_bytes": int(payload_size), "elapsed_s": elapsed, "truncated": truncated}
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        logger.exception("QWEN36_KV_HOST_TIER disk snapshot save FAILED: dir=%s; keeping the previous snapshot", base)
        return None


def _write_order(selected: set, chunk_info: dict, parent_of: dict):
    """Parents before children, so a time-budget cutoff still leaves every written chunk ancestor-closed."""
    def depth(block_hash):
        d = 0
        cur = parent_of.get(block_hash)
        seen = {block_hash}
        while cur is not None and cur in chunk_info and cur not in seen:
            seen.add(cur)
            d += 1
            cur = parent_of.get(cur)
        return d

    return sorted(selected, key=lambda h: (depth(h), -chunk_info[h]["rank"], h))
