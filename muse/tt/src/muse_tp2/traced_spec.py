"""Trace-safe Paged Ring KV Cache for TP=2 DFlash-2 on 2x Blackhole P150a.

Harvested from mando2222/qwen3.8-27b-dflash2-p300x2-q4kv (`dflash2_tp.py:485-548, 780-926`):
- Fixed-size bf16 paged ring KV cache per draft layer (`ring_tokens = sliding_window + 64`
  = 2112 tokens = 33 ring blocks + 1 scratch block = 34 blocks x 4 KV heads x 64 x 128 x 2B
  = ~2.2 MB/layer, ~11 MB total per chip).
- Eliminates O(S) `ttnn.concat([ctx_k, k])` copies and dynamic `attn_mask` shapes so the
  entire 5-layer DFlash-2 draft + context-extend loop can be Metal-Trace captured once and
  replayed at any context length up to 1M tokens.
- Avoids the same-user 32-row tile race in `paged_update_cache` by looping per in-block
  offset `j = 0..block_size-1` (mando2222 `dflash2_tp.py:421-428`).
"""
from __future__ import annotations

import math
import torch
import ttnn

from .dflash2 import DFlash2Config, MuseTP2DFlash2Drafter


DRAFT_PAGE_SIZE = 64


class DFlash2PagedRingCache:
    """Fixed-size bf16 paged ring KV cache for all 5 TP=2 DFlash-2 draft layers."""

    def __init__(self, mesh_device, cfg: DFlash2Config, *, page_size: int = DRAFT_PAGE_SIZE):
        self.mesh_device = mesh_device
        self.cfg = cfg
        self.page_size = int(page_size)
        # Ring must hold sliding_window + block_size rounded up to page_size; +1 scratch block
        self.ring_blocks = math.ceil((cfg.sliding_window + cfg.block_size) / self.page_size)
        self.ring_tokens = self.ring_blocks * self.page_size
        self.scratch_block = self.ring_blocks
        self.total_blocks = self.ring_blocks + 1
        self.nkv_local = cfg.num_kv_heads_per_chip  # 4 per chip at TP=2

        mapper = ttnn.ReplicateTensorToMesh(mesh_device)
        zeros = torch.zeros(
            (self.total_blocks, self.nkv_local, self.page_size, cfg.head_dim),
            dtype=torch.bfloat16,
        )
        self.k_caches: list[object] = []
        self.v_caches: list[object] = []
        for _ in range(cfg.num_hidden_layers):
            self.k_caches.append(
                ttnn.from_torch(
                    zeros, device=mesh_device, dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=mapper,
                )
            )
            self.v_caches.append(
                ttnn.from_torch(
                    zeros, device=mesh_device, dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=mapper,
                )
            )

        # Page table covering ring_blocks + padding to multiple of 256 tokens (mando2222 window_kernel:62)
        pt_cols = max(self.ring_blocks, math.ceil(self.ring_tokens / self.page_size))
        pt_ids = torch.arange(pt_cols, dtype=torch.int32).remainder(self.ring_blocks).reshape(1, pt_cols)
        self.page_table_1 = ttnn.from_torch(
            pt_ids, device=mesh_device, dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
        )
        # Replicated page table for B=block_size bidirectional query batch in decode SDPA
        self.page_table_blk = ttnn.from_torch(
            pt_ids.repeat(cfg.block_size, 1).contiguous(),
            device=mesh_device, dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
        )
        self.cur_context_len: int = 0

    def write_rows(self, layer_idx: int, k_heads_tt, v_heads_tt, *, start_pos: int, n_valid: int) -> None:
        """Write `n_valid` rows from `[1, nkv_local, M, hd]` into ring positions
        `(start_pos + j) % ring_tokens` one row at a time (avoids same-user 32-row tile race)."""
        mapper = ttnn.ReplicateTensorToMesh(self.mesh_device)
        k_buf = self.k_caches[layer_idx]
        v_buf = self.v_caches[layer_idx]
        # Transpose [1, nkv_local, M, hd] -> [M, 1, nkv_local, hd] via per-row slice
        for j in range(n_valid):
            slot = (start_pos + j) % self.ring_tokens
            # Slice single row [1, nkv_local, 1, hd] -> transpose to [1, 1, nkv_local, hd] for paged_update_cache
            kj = ttnn.slice(k_heads_tt, [0, 0, j, 0], [1, self.nkv_local, j + 1, self.cfg.head_dim])
            vj = ttnn.slice(v_heads_tt, [0, 0, j, 0], [1, self.nkv_local, j + 1, self.cfg.head_dim])
            kj_u = ttnn.transpose(kj, 1, 2)
            vj_u = ttnn.transpose(vj, 1, 2)
            kj.deallocate(True)
            vj.deallocate(True)
            idx_tt = ttnn.from_torch(
                torch.tensor([slot], dtype=torch.int32),
                device=self.mesh_device, dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=mapper,
            )
            try:
                ttnn.experimental.paged_update_cache(k_buf, kj_u, update_idxs_tensor=idx_tt, page_table=self.page_table_1)
                ttnn.experimental.paged_update_cache(v_buf, vj_u, update_idxs_tensor=idx_tt, page_table=self.page_table_1)
            finally:
                kj_u.deallocate(True)
                vj_u.deallocate(True)
                idx_tt.deallocate(True)

    def extend_from_aux(
        self,
        drafter: MuseTP2DFlash2Drafter,
        aux_hiddens: list,
        *,
        start_pos: int,
        n_valid: int,
    ) -> None:
        """Project newly accepted target tap hidden states and commit into the paged ring cache."""
        kvs = drafter.update_context_kv(aux_hiddens, pos_start=start_pos)
        for li, (k_tt, v_tt) in enumerate(kvs):
            self.write_rows(li, k_tt, v_tt, start_pos=start_pos, n_valid=n_valid)
            k_tt.deallocate(True)
            v_tt.deallocate(True)
        self.cur_context_len = start_pos + n_valid
