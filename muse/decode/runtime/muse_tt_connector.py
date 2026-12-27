"""MuseTTHandoffConnector: vLLM 0.32 KVConnectorBase_V1 for Muse Glimmer 1.5 TP=4 P/D split.

Imports FP8_E4M3FN KV exported by `tools/muse-glimmer/tp2/server.py` (2x Blackhole P150a TP=2)
over 40GbE into vLLM TP=4's paged FP8 KV cache on 4x RTX 3080.

Muse Glimmer 1.5 has:
  - 52 pure-attention layers (39 SWA-2048 + 13 Global NoPE, zero GDN/Mamba state)
  - 2 KV heads replicated 2x across TP=4: ranks {0, 1} -> head 0, ranks {2, 3} -> head 1
  - HF half-split RoPE/NoPE order (zero K permutation, zero Hadamard rotation)
  - Direct FP8_E4M3FN byte transfer (1 byte/elem, zero dequant/requant kernel)
"""
from __future__ import annotations

import gc
import json
import logging
import mmap
import os
import re
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

log = logging.getLogger(__name__)
SHM_DIR = Path(os.environ.get("MUSE_PD_SHM_DIR", "/dev/shm/muse-pd"))
_HANDOFF_ID_RE = re.compile(r"^[0-9a-f]{16}$")


def _resolve_handoff_path(hid: Any) -> Path | None:
    """Validate handoff_id (`^[0-9a-f]{16}$`) and confine resolved path strictly under SHM_DIR."""
    if not isinstance(hid, str) or not _HANDOFF_ID_RE.fullmatch(hid):
        return None
    shm_root = SHM_DIR.resolve()
    candidate = (shm_root / f"{hid}.bin").resolve()
    if candidate.parent != shm_root:
        return None
    return candidate


def _validate_handoff_header(path: Path, expected_tokens: int, visual_salt: str | None = None) -> bool:
    """Fail-closed header/size check before claiming external matched tokens."""
    try:
        st = path.stat()
        if st.st_size < 8:
            return False
        with open(path, "rb") as f:
            raw_len = f.read(4)
            if len(raw_len) != 4:
                return False
            (hlen,) = struct.unpack("<I", raw_len)
            if hlen == 0 or hlen > 1024 * 1024 or 4 + hlen > st.st_size:
                return False
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        if hdr.get("kv_dtype") != "fp8_e4m3fn":
            return False
        if int(hdr.get("n_tokens", -1)) != expected_tokens or hdr.get("visual_cache_salt") != visual_salt:
            return False
        layers = hdr.get("layers")
        if not isinstance(layers, list) or len(layers) != 52:
            return False
        base = 4 + hlen
        for lm in layers:
            ko, kn = lm["k"]
            vo, vn = lm["v"]
            if ko < 0 or vo < 0 or kn <= 0 or vn <= 0:
                return False
            if base + ko + kn > st.st_size or base + vo + vn > st.st_size:
                return False
        dctx = hdr.get("dflash_ctx")
        if dctx is not None:
            doff, dnb = int(dctx["off"]), int(dctx["nbytes"])
            if doff < 0 or dnb <= 0 or base + doff + dnb > st.st_size:
                return False
        return True
    except Exception:
        return False


@dataclass
class _LoadSpec:
    req_id: str
    handoff_id: str
    n_tokens: int
    block_ids: tuple[tuple[int, ...], ...]  # per kv_cache_group
    local_prefix_tokens: int = 0
    visual_salt: str | None = None


def _write_visual_receipt(path: Path, source: str) -> None:
    try:
        # The receipt is empty so creation publishes the whole record atomically.
        path.with_suffix(f".{source}.ack").touch()
    except OSError:
        log.exception("MUSE_TT_HANDOFF failed to publish visual import receipt")


@dataclass
class MuseTTHandoffMetadata(KVConnectorMetadata):
    loads: list[_LoadSpec] = field(default_factory=list)


class MuseTTHandoffConnector(KVConnectorBase_V1, SupportsHMA):
    """Minimal, zero-copy-mmap vLLM 0.32 KV consumer (HMA-aware) for Muse Glimmer 1.5 TT->RTX P/D."""

    def __init__(self, vllm_config: "VllmConfig", role: KVConnectorRole, kv_cache_config=None):
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        self._import_suffix_only = os.environ.get("MUSE_TT_HANDOFF_SUFFIX_ONLY", "0") == "1"
        self._pending_sched: dict[str, _LoadSpec] = {}
        self._visual_cache_matches: dict[str, Path] = {}
        self.rank = 0
        self.tp = 4
        self.kv_head = 0
        self.block_size = int(vllm_config.cache_config.block_size)
        self.layer_map: dict[int, tuple[int, torch.Tensor, str, int, int]] = {}  # layer_idx -> (gid, tensor, layout, mgr_bs, kb)
        self.draft_gid: int | None = None
        self.draft_mgr_bs: int = self.block_size
        self.draft_kb: int = self.block_size
        self._dflash_model: Any = None
        self._dflash_searched: bool = False
        self._done: set[str] = set()
        self._failed: set[str] = set()
        self._imports = 0

    # --- Scheduler side ---

    def get_num_new_matched_tokens(self, request: "Request", num_computed_tokens: int) -> tuple[int, bool]:
        params = getattr(request, "kv_transfer_params", None) or {}
        hid = params.get("muse_tt_handoff")
        if not hid:
            return 0, False
        p = _resolve_handoff_path(hid)
        if p is None:
            log.warning("MUSE_TT_HANDOFF rejected invalid handoff_id=%r", hid)
            return 0, False
        n_tok = int(params.get("n_tokens", 0))
        prompt_len = len(request.prompt_token_ids)
        visual_salt = params.get("visual_cache_salt")
        if visual_salt is not None:
            self._visual_cache_matches.pop(request.request_id, None)
        if visual_salt is not None and (
            not isinstance(visual_salt, str)
            or not re.fullmatch(r"[a-f0-9]{64}", visual_salt)
            or getattr(request, "cache_salt", None) != visual_salt
        ):
            return 0, False
        # GPU must compute at least the final prompt token.
        if not 0 < n_tok < prompt_len:
            return 0, False
        if visual_salt is None and n_tok <= num_computed_tokens:
            return 0, False
        if not p.exists():
            log.warning("MUSE_TT_HANDOFF missing shm file %s; falling back to local prefill", p)
            return 0, False
        if not _validate_handoff_header(p, n_tok, visual_salt):
            log.warning("MUSE_TT_HANDOFF invalid/corrupt handoff %s; falling back to local prefill", p)
            return 0, False
        if n_tok <= num_computed_tokens:
            self._visual_cache_matches[request.request_id] = p
            return 0, False
        return n_tok - num_computed_tokens, False

    def update_state_after_alloc(self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int):
        cached_visual = self._visual_cache_matches.pop(request.request_id, None)
        if num_external_tokens <= 0:
            if cached_visual is not None:
                _write_visual_receipt(cached_visual, "cached")
            return
        params = getattr(request, "kv_transfer_params", None) or {}
        hid = params.get("muse_tt_handoff")
        if _resolve_handoff_path(hid) is None:
            return
        n_tok = int(params.get("n_tokens", 0))
        # Muse's synchronous consumer reports exactly the N-1 range minus
        # the block-aligned local hit. The scheduler passes that external
        # count back after allocation, while request.num_computed_tokens
        # has yet to include the locally matched blocks.
        visual_salt = params.get("visual_cache_salt")
        preserve_prefix = self._import_suffix_only or visual_salt is not None
        local_prefix_tokens = n_tok - num_external_tokens if preserve_prefix else 0
        if local_prefix_tokens < 0:
            raise ValueError(f"TT external load exceeds the handoff ({num_external_tokens} > {n_tok})")
        b_ids = tuple(tuple(g) for g in blocks.get_block_ids())
        self._pending_sched[request.request_id] = _LoadSpec(
            request.request_id, str(hid), n_tok, b_ids, local_prefix_tokens, visual_salt
        )

    def build_connector_meta(self, scheduler_output: "SchedulerOutput") -> KVConnectorMetadata:
        meta = MuseTTHandoffMetadata(loads=list(self._pending_sched.values()))
        self._pending_sched.clear()
        return meta

    def request_finished(self, request: "Request", block_ids: list[int]):
        self._visual_cache_matches.pop(request.request_id, None)
        params = getattr(request, "kv_transfer_params", None) or {}
        p = _resolve_handoff_path(params.get("muse_tt_handoff"))
        if p is not None:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        return False, None

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        return self.request_finished(request, block_ids[0] if block_ids else [])

    # --- Worker side ---

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        from vllm.distributed.parallel_state import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )
        from vllm.model_executor.models.utils import extract_layer_index

        self.tp = get_tensor_model_parallel_world_size()
        self.rank = get_tensor_model_parallel_rank()
        # 2x KV-head replication: ranks {0, 1} -> head 0, ranks {2, 3} -> head 1
        self.kv_head = self.rank // max(1, self.tp // 2)
        cfg = self._kv_cache_config
        for gid, g in enumerate(cfg.kv_cache_groups):
            mgr_bs = int(getattr(g.kv_cache_spec, "block_size", self.block_size))
            for name in g.layer_names:
                if name not in kv_caches:
                    continue
                li = extract_layer_index(name)
                if li >= 52:
                    if self.draft_gid is None:
                        t_d = kv_caches[name]
                        self.draft_gid = gid
                        self.draft_mgr_bs = mgr_bs
                        self.draft_kb = int(t_d.shape[2]) if t_d.ndim == 4 else self.block_size
                    continue
                t = kv_caches[name]
                # Detect vLLM KV cache layout and kernel block size from shape
                if t.ndim == 4 and t.shape[3] == 256:
                    layout = "B_H_BS_2D"
                    kb = int(t.shape[2])
                elif t.ndim == 5 and t.shape[0] == 2:
                    layout = "2_B_BS_H_D" if t.shape[2] == self.block_size else "2_B_H_BS_D"
                    kb = int(t.shape[2] if layout == "2_B_BS_H_D" else t.shape[3])
                elif t.ndim == 5 and t.shape[1] == 2:
                    layout = "B_2_BS_H_D" if t.shape[2] == self.block_size else "B_2_H_BS_D"
                    kb = int(t.shape[2] if layout == "B_2_BS_H_D" else t.shape[3])
                else:
                    layout = f"unknown_{tuple(t.shape)}"
                    kb = self.block_size
                self.layer_map[li] = (gid, t, layout, mgr_bs, kb)

        sample = next(iter(self.layer_map.values()), None)
        sample_shape = tuple(sample[1].shape) if sample else ()
        sample_layout = sample[2] if sample else "none"
        sample_mgr_bs = sample[3] if sample else 0
        sample_kb = sample[4] if sample else 0
        print(
            f"MUSE_TT_HANDOFF engaged (pid {os.getpid()}) rank={self.rank}/{self.tp} "
            f"kv_head={self.kv_head} layers={len(self.layer_map)} mgr_bs={sample_mgr_bs} kb={sample_kb} "
            f"shape={sample_shape} layout={sample_layout} draft_gid={self.draft_gid} "
            f"MUSE_TT_HANDOFF_SUFFIX_ONLY engaged={int(self._import_suffix_only)}",
            file=sys.stderr,
            flush=True,
        )

    def _get_dflash_model(self):
        if not self._dflash_searched:
            self._dflash_searched = True
            f = sys._getframe(1)
            for _ in range(16):
                if f is None:
                    break
                obj = f.f_locals.get("self")
                spec = getattr(obj, "speculator", None) if obj is not None else None
                m = getattr(spec, "model", None) if spec is not None else None
                if m is not None and hasattr(m, "precompute_and_store_context_kv"):
                    self._dflash_model = m
                    dgid = getattr(spec, "draft_kv_cache_group_id", None)
                    if isinstance(dgid, int) and dgid >= 0:
                        self.draft_gid = dgid
                        if self._kv_cache_config is not None and dgid < len(self._kv_cache_config.kv_cache_groups):
                            dg = self._kv_cache_config.kv_cache_groups[dgid]
                            self.draft_mgr_bs = int(getattr(dg.kv_cache_spec, "block_size", self.block_size))
                    break
                f = f.f_back
            if self.rank == 0:
                print(
                    f"MUSE_TT_HANDOFF dflash_model={type(self._dflash_model).__name__ if self._dflash_model is not None else 'missing'} "
                    f"draft_gid={self.draft_gid}",
                    file=sys.stderr,
                    flush=True,
                )
        return self._dflash_model

    def _import_one(self, spec: _LoadSpec) -> None:
        t0 = time.perf_counter()
        p = _resolve_handoff_path(spec.handoff_id)
        if p is None:
            raise ValueError(f"Invalid handoff_id: {spec.handoff_id!r}")
        h = self.kv_head
        with open(p, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                (hlen,) = struct.unpack_from("<I", mm, 0)
                hdr = json.loads(bytes(mm[4 : 4 + hlen]).decode("utf-8"))
                base = 4 + hlen
                if hdr.get("kv_dtype") != "fp8_e4m3fn":
                    raise ValueError(f"Expected fp8_e4m3fn handoff, got {hdr.get('kv_dtype')}")
                if hdr.get("visual_cache_salt") != spec.visual_salt:
                    raise ValueError("TT visual export identity changed before import")
                for lm in hdr["layers"]:
                    li = int(lm["layer"])
                    entry = self.layer_map.get(li)
                    if entry is None:
                        continue
                    gid, kv_t, layout, mgr_bs, kb = entry
                    if gid >= len(spec.block_ids):
                        continue
                    blocks = spec.block_ids[gid]
                    rows = int(lm["rows"])
                    start_pos = int(lm["start"])
                    skip_rows = max(0, spec.local_prefix_tokens - start_pos)
                    if skip_rows >= rows:
                        continue
                    k_off, k_nb = lm["k"]
                    v_off, v_nb = lm["v"]
                    # Slice before packing the rank's KV head for H2D. In
                    # particular, do not overwrite shared local prefix blocks.
                    k_np = np.frombuffer(mm, dtype=np.uint8, count=k_nb, offset=base + k_off).reshape(rows, 2, 128)[skip_rows:, h, :]
                    v_np = np.frombuffer(mm, dtype=np.uint8, count=v_nb, offset=base + v_off).reshape(rows, 2, 128)[skip_rows:, h, :]
                    k_gpu = torch.from_numpy(np.ascontiguousarray(k_np)).to(kv_t.device, non_blocking=True)
                    v_gpu = torch.from_numpy(np.ascontiguousarray(v_np)).to(kv_t.device, non_blocking=True)
                    kv_u8 = kv_t.view(torch.uint8)
                    # Hybrid allocator maps each manager block (mgr_bs) to (mgr_bs // kb) dense kernel blocks.
                    # Under HMA, expired SWA blocks use null_block_id == 0; skip them so we never write block 0.
                    ratio = mgr_bs // kb
                    positions = torch.arange(start_pos + skip_rows, start_pos + rows, device=kv_t.device, dtype=torch.long)
                    blk_idx_t = torch.tensor(blocks, device=kv_t.device, dtype=torch.long)
                    mgr_blk = blk_idx_t[positions // mgr_bs]
                    valid = mgr_blk != 0
                    if not bool(valid.all()):
                        positions = positions[valid]
                        mgr_blk = mgr_blk[valid]
                        k_gpu = k_gpu[valid]
                        v_gpu = v_gpu[valid]
                    if positions.numel() == 0:
                        del k_np, v_np
                        continue
                    phys_blk = mgr_blk * ratio + (positions % mgr_bs) // kb
                    slot = positions % kb
                    if layout == "B_H_BS_2D":
                        kv_u8[phys_blk, 0, slot, :128] = k_gpu
                        kv_u8[phys_blk, 0, slot, 128:256] = v_gpu
                    elif layout == "2_B_BS_H_D":
                        kv_u8[0, phys_blk, slot, 0, :] = k_gpu
                        kv_u8[1, phys_blk, slot, 0, :] = v_gpu
                    elif layout == "2_B_H_BS_D":
                        kv_u8[0, phys_blk, 0, slot, :] = k_gpu
                        kv_u8[1, phys_blk, 0, slot, :] = v_gpu
                    elif layout == "B_2_BS_H_D":
                        kv_u8[phys_blk, 0, slot, 0, :] = k_gpu
                        kv_u8[phys_blk, 1, slot, 0, :] = v_gpu
                    elif layout == "B_2_H_BS_D":
                        kv_u8[phys_blk, 0, 0, slot, :] = k_gpu
                        kv_u8[phys_blk, 1, 0, slot, :] = v_gpu
                    else:
                        raise RuntimeError(f"Unsupported KV cache layout: {layout}")
                    del k_np, v_np

                # Populate DFlash-2 5-layer prompt context KV cache so speculative decode
                # retains full 2048-token acceptance immediately after TT->RTX handoff.
                dctx = hdr.get("dflash_ctx")
                if (dctx is not None and self.draft_gid is not None and self.draft_gid < len(spec.block_ids)
                        and int(dctx["start"]) + int(dctx["rows"]) > spec.local_prefix_tokens):
                    dmodel = self._get_dflash_model()
                    if dmodel is not None:
                        d_start = int(dctx["start"])
                        d_rows = int(dctx["rows"])
                        d_skip = max(0, spec.local_prefix_tokens - d_start)
                        d_dim = int(dctx["dim"])
                        d_off = int(dctx["off"])
                        d_nb = int(dctx["nbytes"])
                        sample_dev = next(iter(self.layer_map.values()))[1].device
                        ctx_u16 = np.frombuffer(mm, dtype=np.uint16, count=d_nb // 2, offset=base + d_off).reshape(d_rows, d_dim)[d_skip:]
                        ctx_gpu = torch.from_numpy(np.ascontiguousarray(ctx_u16)).view(torch.bfloat16).to(sample_dev, non_blocking=True)
                        d_pos = torch.arange(d_start + d_skip, d_start + d_rows, device=sample_dev, dtype=torch.int64)
                        d_blocks = spec.block_ids[self.draft_gid]
                        d_blk_t = torch.tensor(d_blocks, device=sample_dev, dtype=torch.long)
                        d_ratio = self.draft_mgr_bs // self.draft_kb
                        d_mgr_blk = d_blk_t[d_pos // self.draft_mgr_bs]
                        d_valid = d_mgr_blk != 0
                        if not bool(d_valid.all()):
                            d_pos = d_pos[d_valid]
                            d_mgr_blk = d_mgr_blk[d_valid]
                            ctx_gpu = ctx_gpu[d_valid]
                        if d_pos.numel() > 0:
                            d_phys = d_mgr_blk * d_ratio + (d_pos % self.draft_mgr_bs) // self.draft_kb
                            d_slot_map = d_phys * self.draft_kb + (d_pos % self.draft_kb)
                            dmodel.precompute_and_store_context_kv(ctx_gpu, d_pos, d_slot_map)
                            if self.rank == 0 and self._imports < 3:
                                print(
                                    f"MUSE_TT_HANDOFF dflash_ctx_populated start={int(d_pos[0])} rows={int(d_pos.numel())}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                        del ctx_u16
            finally:
                mm.close()
        if spec.visual_salt is not None:
            _write_visual_receipt(p, f"rank{self.rank}")
        self._imports += 1
        if self.rank == 0:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if self._import_suffix_only:
                print(
                    f"MUSE_TT_HANDOFF imported {spec.handoff_id} ({spec.n_tokens} toks, 52L FP8) "
                    f"in {elapsed_ms:.2f} ms (total={self._imports}) "
                    f"local_prefix_tokens={spec.local_prefix_tokens}",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                log.info(
                    "MUSE_TT_HANDOFF imported %s (%d toks, 52L FP8) in %.2f ms (total=%d)",
                    spec.handoff_id, spec.n_tokens, elapsed_ms, self._imports,
                )

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        meta = self._get_connector_metadata()
        if not isinstance(meta, MuseTTHandoffMetadata) or not meta.loads:
            return
        for spec in meta.loads:
            try:
                self._import_one(spec)
                self._done.add(spec.req_id)
            except Exception:
                log.exception("MUSE_TT_HANDOFF failed import for %s (failing closed)", spec.req_id)
                self._failed.add(spec.req_id)
                raise

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(self, layer_name: str, kv_layer: torch.Tensor, attn_metadata: Any, **kwargs: Any) -> None:
        return

    def wait_for_save(self) -> None:
        return

    def get_finished(self, finished_req_ids: set[str]):
        # Synchronous load (load_kv_async=False): vLLM only expects finished_recving for async loads
        self._done.clear()
        self._failed.clear()
        return None, None
