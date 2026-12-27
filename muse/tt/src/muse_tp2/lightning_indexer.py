"""Clean-room Lightning Indexer for Muse Glimmer 1.5 TP=2 long-context prefill (>64k).

Loads the pre-trained 13-layer Global NoPE Lightning Indexer weights
(`lightning_indexer_bf16.safetensors` from `exit-the-moat/Muse-Glimmer-1.5-30B-Lightning-Indexer`,
MITNC-1.0; weights only, no code) and compacts past 64-token KV pages into a fixed
512-block (32k) page table for `ttnn.transformer.chunked_scaled_dot_product_attention`
on body chunks past `min_ctx`.

Three explicit, self-identifying modes:
  1. `MUSE_TP2_LIGHTNING_INDEXER=1`        CPU reference `MuseLightningIndexer`
                                           (logs `MUSE_TP2_LIGHTNING_INDEXER engaged`).
  2. `MUSE_TP2_LIGHTNING_INDEXER_DEVICE=1` on-device Blackhole `DeviceLightningIndexer`
                                           (logs `MUSE_TP2_LIGHTNING_INDEXER_DEVICE engaged`).
     Q/K projections, 64-token page K pooling and the `[P]` page-importance scores run
     on the mesh; only tiny pooled page keys, the 1 KB head-gate projection and the
     ~6 KB `[P]` score vector cross D2H (instead of the full `[2048, 6656]` normed_x per
     layer/chunk: 17 GB at 96k -> ~11 MB).
  3. `MUSE_TP2_LIGHTNING_INDEXER_SHADOW=1` runs BOTH device and CPU paths and compares
                                           selected page IDs + page-score correlation,
                                           logging every mismatch (banner
                                           `MUSE_TP2_LIGHTNING_INDEXER_SHADOW engaged`).

Zero-regression invariants:
  1. Opt-in via env flags above.
  2. Never runs when `total_tokens <= min_ctx` (default 65,536) -> 0 overhead, 0 logit delta.
  3. Final prompt chunk ALWAYS returns `None` -> exact Dense Global SDPA for exported KV & logits.
  4. `reset()` clears all 13 per-layer page banks; consecutive requests cannot leak state.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

GLOBAL_LAYERS: tuple[int, ...] = tuple(range(3, 52, 4))  # 13 Global NoPE layers: 3,7,11,...,51
PAGE_SIZE: int = 64
NUM_Q_HEADS: int = 8
NUM_KV_HEADS: int = 2
HEAD_DIM: int = 128
GQA_GROUP: int = NUM_Q_HEADS // NUM_KV_HEADS  # 4
RMS_NORM_EPS: float = 1e-6
QUERY_STRIDE: int = 32


def rms_norm_unweighted(x: torch.Tensor, eps: float = RMS_NORM_EPS) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def score_pages(
    q_norm: torch.Tensor,
    k_pages_norm: torch.Tensor,
    w_raw: torch.Tensor,
) -> torch.Tensor:
    """Compute per-page importance scores from query representations and pooled page keys.

    Args:
        q_norm: `[N_q, 8, 128]` RMS-normalized query heads (float32 or bf16).
        k_pages_norm: `[P, 2, 128]` RMS-normalized mean-pooled 64-token page keys.
        w_raw: `[N_q, 8]` raw per-head importance gate logits.

    Returns:
        `[P]` float32 importance score per past 64-token page (max-pooled across queries in chunk).
    """
    if k_pages_norm.shape[0] == 0:
        return torch.empty((0,), dtype=torch.float32, device=q_norm.device)
    qf = q_norm.float()  # [Nq, 8, 128]
    kf = k_pages_norm.float()  # [P, 2, 128]
    # Expand 2 KV heads to 8 Q heads (GQA group size 4)
    kf_rep = kf.repeat_interleave(GQA_GROUP, dim=1)  # [P, 8, 128]
    # [Nq, 8, P]
    dots = torch.einsum("qhd,phd->qhp", qf, kf_rep) / math.sqrt(HEAD_DIM)
    gates = F.softplus(w_raw.float()).unsqueeze(-1)  # [Nq, 8, 1]
    per_q_scores = (gates * F.softplus(dots)).sum(dim=1)  # [Nq, P]
    # Max across query positions in the chunk preserves any needle attended by any query in the chunk
    return per_q_scores.max(dim=0).values


def validate_compacted_blocks(
    blocks: Sequence[int],
    *,
    num_past_blocks: int,
    num_cur_blocks: int,
    sink_blocks: int = 4,
    topk_blocks: int = 380,
    tail_blocks: int = 128,
) -> list[int]:
    """Fail-closed validation of a compacted sparse page table.

    Catches out-of-bounds page IDs, duplicates, unsorted output, missing sink/current
    pages and — critically for retrieval — omitted tail (local window) pages.
    """
    ids = [int(b) for b in blocks]
    total_pages = int(num_past_blocks) + int(num_cur_blocks)
    budget = int(sink_blocks) + int(topk_blocks) + int(tail_blocks)

    if len(ids) != len(set(ids)):
        dup = sorted({b for b in ids if ids.count(b) > 1})
        raise ValueError(f"duplicate page IDs in compacted page table: {dup[:8]}")
    oob = [b for b in ids if b < 0 or b >= total_pages]
    if oob:
        raise ValueError(
            f"out-of-bounds page IDs {oob[:8]} for num_past={num_past_blocks} "
            f"num_cur={num_cur_blocks} (valid range [0, {total_pages}))"
        )
    if ids != sorted(ids):
        raise ValueError("compacted page IDs are not sorted ascending")

    id_set = set(ids)
    missing_cur = [b for b in range(num_past_blocks, num_past_blocks + num_cur_blocks) if b not in id_set]
    if missing_cur:
        raise ValueError(f"missing current-page IDs: {missing_cur[:8]}")
    sink_end = min(int(sink_blocks), int(num_past_blocks))
    missing_sink = [b for b in range(sink_end) if b not in id_set]
    if missing_sink:
        raise ValueError(f"missing sink-page IDs: {missing_sink[:8]}")
    tail_start = max(0, int(num_past_blocks) - int(tail_blocks))
    missing_tail = [b for b in range(tail_start, int(num_past_blocks)) if b not in id_set]
    if missing_tail:
        raise ValueError(f"missing tail-page IDs: {missing_tail[:8]}")

    expected_len = (num_past_blocks if num_past_blocks <= budget else budget) + num_cur_blocks
    if len(ids) != expected_len:
        raise ValueError(f"compacted page table length {len(ids)} != expected {expected_len}")
    if num_past_blocks > budget:
        mid_lo = int(sink_blocks)
        mid_hi = int(num_past_blocks) - int(tail_blocks)
        mid_selected = [b for b in ids if mid_lo <= b < mid_hi]
        if len(mid_selected) != int(topk_blocks):
            raise ValueError(f"selected middle pages {len(mid_selected)} != topk_blocks {topk_blocks}")
    return ids


def select_compacted_blocks(
    page_scores: torch.Tensor,
    *,
    num_past_blocks: int,
    num_cur_blocks: int,
    sink_blocks: int = 4,
    topk_blocks: int = 380,
    tail_blocks: int = 128,
) -> list[int]:
    """Select sorted unique compacted past block IDs + current chunk block IDs.

    Returns `512 + num_cur_blocks` block IDs when `num_past_blocks >= sink + topk + tail`.
    """
    budget = sink_blocks + topk_blocks + tail_blocks
    cur_ids = list(range(num_past_blocks, num_past_blocks + num_cur_blocks))
    if num_past_blocks <= budget:
        blocks = list(range(num_past_blocks)) + cur_ids
        validate_compacted_blocks(
            blocks,
            num_past_blocks=num_past_blocks,
            num_cur_blocks=num_cur_blocks,
            sink_blocks=sink_blocks,
            topk_blocks=topk_blocks,
            tail_blocks=tail_blocks,
        )
        return blocks

    sink_ids = list(range(sink_blocks))
    tail_start = num_past_blocks - tail_blocks
    tail_ids = list(range(tail_start, num_past_blocks))

    mid_lo = sink_blocks
    mid_hi = tail_start
    mid_scores = page_scores[mid_lo:mid_hi]
    k = min(topk_blocks, mid_hi - mid_lo)
    top_rel = torch.topk(mid_scores, k=k, largest=True, sorted=False).indices.tolist()
    mid_ids = sorted(mid_lo + i for i in top_rel)
    blocks = sink_ids + mid_ids + tail_ids + cur_ids
    validate_compacted_blocks(
        blocks,
        num_past_blocks=num_past_blocks,
        num_cur_blocks=num_cur_blocks,
        sink_blocks=sink_blocks,
        topk_blocks=topk_blocks,
        tail_blocks=tail_blocks,
    )
    return blocks


def load_indexer_weights(weights_path: str | Path) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Load the 13 Global NoPE layers' (q_proj, k_proj, w_proj) weights as bf16 CPU tensors."""
    from safetensors import safe_open

    p = Path(weights_path)
    if not p.is_file():
        raise FileNotFoundError(f"Lightning Indexer weights not found: {p}")
    weights: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    with safe_open(str(p), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for li in GLOBAL_LAYERS:
            prefix = f"l{li:02d}"
            qk_key = f"{prefix}.q_proj.weight" if f"{prefix}.q_proj.weight" in keys else f"layers.{li}.q_proj.weight"
            kk_key = f"{prefix}.k_proj.weight" if f"{prefix}.k_proj.weight" in keys else f"layers.{li}.k_proj.weight"
            wk_key = f"{prefix}.w_proj.weight" if f"{prefix}.w_proj.weight" in keys else f"layers.{li}.w_proj.weight"
            if qk_key not in keys:
                # Fallback: discover by layer index substring
                qk_key = next(k for k in keys if (f"l{li:02d}" in k or f".{li}." in k) and "q_proj" in k)
                kk_key = next(k for k in keys if (f"l{li:02d}" in k or f".{li}." in k) and "k_proj" in k)
                wk_key = next(k for k in keys if (f"l{li:02d}" in k or f".{li}." in k) and "w_proj" in k)
            weights[li] = (
                f.get_tensor(qk_key).to(torch.bfloat16),
                f.get_tensor(kk_key).to(torch.bfloat16),
                f.get_tensor(wk_key).to(torch.bfloat16),
            )
    return weights


class MuseLightningIndexer:
    """Host-backed / TTNN-ready Lightning Indexer for the 13 Global NoPE layers."""

    uses_device: bool = False
    mode: str = "cpu"

    def __init__(
        self,
        weights_path: str | Path,
        *,
        min_ctx: int = 65536,
        sink_blocks: int = 4,
        topk_blocks: int = 380,
        tail_blocks: int = 128,
    ):
        self.weights_path = Path(weights_path)
        self.min_ctx = int(min_ctx)
        self.sink_blocks = int(sink_blocks)
        self.topk_blocks = int(topk_blocks)
        self.tail_blocks = int(tail_blocks)
        self.budget_blocks = self.sink_blocks + self.topk_blocks + self.tail_blocks
        self.weights = load_indexer_weights(self.weights_path)
        self.keystore: dict[int, list[torch.Tensor]] = {li: [] for li in GLOBAL_LAYERS}

        self.banner = (
            f"MUSE_TP2_LIGHTNING_INDEXER engaged: layers={len(self.weights)} "
            f"min_ctx={self.min_ctx} topk_blocks={self.budget_blocks} "
            f"({self.sink_blocks} sink + {self.topk_blocks} topk + {self.tail_blocks} tail)"
        )

    def reset(self) -> None:
        for li in GLOBAL_LAYERS:
            self.keystore[li].clear()

    def should_use_sparse(self, *, total_tokens: int, chunk_start: int, n_real: int) -> bool:
        """Zero-regression gate: only body chunks past `min_ctx` use sparse global SDPA."""
        if total_tokens <= self.min_ctx:
            return False
        if chunk_start < self.min_ctx:
            return False
        if chunk_start + n_real >= total_tokens:
            return False  # Final prompt chunk ALWAYS runs exact Dense Global SDPA
        return True

    def update_and_select_with_scores(
        self,
        layer_idx: int,
        x_norm_bf16: torch.Tensor,
        *,
        total_tokens: int,
        chunk_start: int,
        n_real: int,
        query_stride: int = QUERY_STRIDE,
    ) -> tuple[list[int] | None, torch.Tensor | None]:
        """Update compressed 64-token keystore and return `(compacted block IDs, page scores)`.

        Returns `(None, None)` whenever exact Dense Global SDPA should be used.
        """
        if layer_idx not in self.weights or total_tokens <= self.min_ctx:
            return None, None
        wq, wk, ww = self.weights[layer_idx]
        x = x_norm_bf16[:n_real].to(torch.bfloat16)  # [n_real, H]

        # Project and mean-pool keys into 64-token pages
        k_raw = F.linear(x, wk).reshape(n_real, NUM_KV_HEADS, HEAD_DIM)
        k_norm = rms_norm_unweighted(k_raw)
        n_full_pages = n_real // PAGE_SIZE
        if n_full_pages > 0:
            k_pages = k_norm[: n_full_pages * PAGE_SIZE].reshape(n_full_pages, PAGE_SIZE, NUM_KV_HEADS, HEAD_DIM).mean(dim=1)
            self.keystore[layer_idx].append(k_pages.to(torch.bfloat16))
        if n_real % PAGE_SIZE != 0:
            k_rem = k_norm[n_full_pages * PAGE_SIZE :].mean(dim=0, keepdim=True)
            self.keystore[layer_idx].append(k_rem.to(torch.bfloat16))

        if not self.should_use_sparse(total_tokens=total_tokens, chunk_start=chunk_start, n_real=n_real):
            return None, None

        # Past pages exclude the pages just appended for the current chunk
        num_cur_blocks = math.ceil(n_real / PAGE_SIZE)
        all_k = torch.cat(self.keystore[layer_idx], dim=0)
        past_k = all_k[:-num_cur_blocks] if num_cur_blocks > 0 else all_k
        num_past_blocks = past_k.shape[0]

        # Stride-sample queries across the chunk to score all past pages quickly
        q_in = x[::query_stride]
        q_norm = rms_norm_unweighted(F.linear(q_in, wq).reshape(-1, NUM_Q_HEADS, HEAD_DIM))
        w_raw = F.linear(q_in, ww)
        scores = score_pages(q_norm, past_k, w_raw)
        blocks = select_compacted_blocks(
            scores,
            num_past_blocks=num_past_blocks,
            num_cur_blocks=num_cur_blocks,
            sink_blocks=self.sink_blocks,
            topk_blocks=self.topk_blocks,
            tail_blocks=self.tail_blocks,
        )
        validate_compacted_blocks(
            blocks,
            num_past_blocks=num_past_blocks,
            num_cur_blocks=num_cur_blocks,
            sink_blocks=self.sink_blocks,
            topk_blocks=self.topk_blocks,
            tail_blocks=self.tail_blocks,
        )
        return blocks, scores

    def update_and_select(
        self,
        layer_idx: int,
        x_norm_bf16: torch.Tensor,
        *,
        total_tokens: int,
        chunk_start: int,
        n_real: int,
        query_stride: int = QUERY_STRIDE,
    ) -> list[int] | None:
        """Update compressed 64-token keystore and optionally return compacted block IDs.

        Returns `None` whenever exact Dense Global SDPA should be used.
        """
        blocks, _ = self.update_and_select_with_scores(
            layer_idx,
            x_norm_bf16,
            total_tokens=total_tokens,
            chunk_start=chunk_start,
            n_real=n_real,
            query_stride=query_stride,
        )
        return blocks


def _normalize_tt_dtype_name(name: str) -> str:
    key = str(name).strip().lower()
    if key in ("bf16", "bfloat16"):
        return "bf16"
    if key in ("bfp8", "bf8", "bfloat8_b"):
        return "bfp8"
    raise ValueError(f"Unsupported Lightning Indexer device dtype: {name!r} (use bf16 or bfp8)")


class DeviceLightningIndexer:
    """On-device Blackhole Lightning Indexer for the 13 Global NoPE layers.

    Weights are replicated across the mesh (1,2), DRAM-resident TILE BF16/BFP8 (~426 MiB
    BF16 or ~231 MiB BFP8 across both chips for all 13 layers). Per chunk the K projection
    and 64-token page pooling run on-device; only tiny pooled page keys cross D2H. On body
    chunks past `min_ctx`, Q projection and the page importance score `[P]` run on-device
    and only the ~6 KB score vector is downloaded to run the deterministic top-k selection.
    """

    uses_device: bool = True

    def __init__(
        self,
        weights_path: str | Path,
        *,
        mesh_device=None,
        min_ctx: int = 65536,
        sink_blocks: int = 4,
        topk_blocks: int = 380,
        tail_blocks: int = 128,
        weight_dtype: str = "bf16",
        shadow: bool = False,
        shadow_cpu: MuseLightningIndexer | None = None,
        ttnn_module=None,
        verbose: bool = True,
    ):
        self.weights_path = Path(weights_path)
        self.mesh_device = mesh_device
        self.min_ctx = int(min_ctx)
        self.sink_blocks = int(sink_blocks)
        self.topk_blocks = int(topk_blocks)
        self.tail_blocks = int(tail_blocks)
        self.budget_blocks = self.sink_blocks + self.topk_blocks + self.tail_blocks
        self.weight_dtype_name = _normalize_tt_dtype_name(weight_dtype)

        if ttnn_module is None:
            import ttnn as _ttnn  # lazy import: host unit tests need not have ttnn installed

            self._tt = _ttnn
            self._real_ttnn = True
        else:
            self._tt = ttnn_module
            self._real_ttnn = False

        tt = self._tt
        self._bf16 = tt.bfloat16
        self._f32 = tt.float32
        self._weight_dtype = tt.bfloat16 if self.weight_dtype_name == "bf16" else tt.bfloat8_b

        self._matmul_ck = None
        self._norm_ck = None
        self._score_ck = None
        if self.mesh_device is not None and hasattr(self.mesh_device, "arch") and hasattr(tt, "init_device_compute_kernel_config"):
            arch = self.mesh_device.arch()
            mat_fid = tt.MathFidelity.HiFi4 if self.weight_dtype_name == "bf16" else tt.MathFidelity.HiFi2
            self._matmul_ck = tt.init_device_compute_kernel_config(
                arch,
                math_fidelity=mat_fid,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=False,
            )
            self._norm_ck = tt.init_device_compute_kernel_config(
                arch,
                math_fidelity=tt.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=False,
            )
            self._score_ck = self._norm_ck

        cpu_weights = load_indexer_weights(self.weights_path)
        self._hidden_size = int(cpu_weights[GLOBAL_LAYERS[0]][0].shape[1])
        self._wq: dict[int, Any] = {}
        self._wk: dict[int, Any] = {}
        self._ww: dict[int, Any] = {}
        for li in GLOBAL_LAYERS:
            wq, wk, ww = cpu_weights[li]
            if int(wq.shape[1]) != self._hidden_size or int(wk.shape[1]) != self._hidden_size:
                raise ValueError(f"Layer {li}: inconsistent Weight shapes wq={tuple(wq.shape)} wk={tuple(wk.shape)}")
            if int(wq.shape[0]) != NUM_Q_HEADS * HEAD_DIM:
                raise ValueError(f"Layer {li}: wq shape {tuple(wq.shape)} must have {NUM_Q_HEADS * HEAD_DIM} rows")
            if int(wk.shape[0]) != NUM_KV_HEADS * HEAD_DIM:
                raise ValueError(f"Layer {li}: wk shape {tuple(wk.shape)} must have {NUM_KV_HEADS * HEAD_DIM} rows")
            if int(ww.shape[0]) != NUM_Q_HEADS:
                raise ValueError(f"Layer {li}: ww shape {tuple(ww.shape)} must have {NUM_Q_HEADS} rows")
            # F.linear(x, w) == x @ w.T; TTNN linear takes [1,1,K,N] = w.T
            wq_kn = wq.transpose(0, 1).contiguous().reshape(1, 1, self._hidden_size, NUM_Q_HEADS * HEAD_DIM)
            wk_kn = wk.transpose(0, 1).contiguous().reshape(1, 1, self._hidden_size, NUM_KV_HEADS * HEAD_DIM)
            ww_t = ww.transpose(0, 1).contiguous()  # [H, 8]
            # ttnn.linear N must be tile-aligned (32); columns 8..31 are unused and zero-padded.
            ww_kn = torch.zeros((self._hidden_size, 32), dtype=ww_t.dtype)
            ww_kn[:, :NUM_Q_HEADS] = ww_t
            ww_kn = ww_kn.reshape(1, 1, self._hidden_size, 32)
            self._wq[li] = self._upload_weight(wq_kn)
            self._wk[li] = self._upload_weight(wk_kn)
            self._ww[li] = self._upload_weight(ww_kn)
        # Host CPU weight copy is intentionally released here in device mode.
        del cpu_weights

        self.keystore: dict[int, list[torch.Tensor]] = {li: [] for li in GLOBAL_LAYERS}
        self._shadow_cpu: MuseLightningIndexer | None = None
        if shadow and shadow_cpu is None:
            shadow_cpu = MuseLightningIndexer(
                self.weights_path,
                min_ctx=self.min_ctx,
                sink_blocks=self.sink_blocks,
                topk_blocks=self.topk_blocks,
                tail_blocks=self.tail_blocks,
            )
        self._shadow_cpu = shadow_cpu
        self.mode = "shadow" if self._shadow_cpu is not None else "device"
        self.shadow_stats: dict[str, Any] = {
            "checks": 0,
            "page_table_exact": 0,
            "mismatches": 0,
            "score_corr_min": None,
            "score_corr_sum": 0.0,
            "score_corr_n": 0,
            "score_abs_diff_max": None,
            "mismatch_log": [],
        }
        self.stats: dict[str, Any] = {
            "calls": 0,
            "sparse_calls": 0,
            "d2h_bytes": 0,
            "page_keys_d2h_bytes": 0,
            "w_gates_d2h_bytes": 0,
            "scores_d2h_bytes": 0,
            "shadow_d2h_bytes": 0,
            "h2d_bytes": 0,
        }
        if self.mode == "shadow":
            self.banner = (
                f"MUSE_TP2_LIGHTNING_INDEXER_SHADOW engaged: layers={len(self._wq)} mode=device+cpu_shadow "
                f"min_ctx={self.min_ctx} topk_blocks={self.budget_blocks} "
                f"({self.sink_blocks} sink + {self.topk_blocks} topk + {self.tail_blocks} tail) "
                f"dtype={self.weight_dtype_name} device_d2h=page_keys+w_gates+score_vector"
            )
        else:
            self.banner = (
                f"MUSE_TP2_LIGHTNING_INDEXER_DEVICE engaged: layers={len(self._wq)} "
                f"min_ctx={self.min_ctx} topk_blocks={self.budget_blocks} "
                f"({self.sink_blocks} sink + {self.topk_blocks} topk + {self.tail_blocks} tail) "
                f"dtype={self.weight_dtype_name} device_d2h=page_keys+w_gates+score_vector"
            )
        if verbose:
            print(self.banner, flush=True)

    # ------------------------------------------------------------------ helpers
    def _upload_weight(self, tensor: torch.Tensor):
        tt = self._tt
        return tt.from_torch(
            tensor.contiguous(),
            device=self.mesh_device,
            dtype=self._weight_dtype,
            layout=tt.TILE_LAYOUT,
            memory_config=tt.DRAM_MEMORY_CONFIG,
            mesh_mapper=tt.ReplicateTensorToMesh(self.mesh_device),
        )

    def _upload_activation(self, tensor: torch.Tensor, *, dtype):
        tt = self._tt
        t = tensor.contiguous()
        self.stats["h2d_bytes"] += int(t.numel() * t.element_size())
        return tt.from_torch(
            t,
            device=self.mesh_device,
            dtype=dtype,
            layout=tt.TILE_LAYOUT,
            memory_config=tt.DRAM_MEMORY_CONFIG,
            mesh_mapper=tt.ReplicateTensorToMesh(self.mesh_device),
        )

    def _to_host(self, tensor, *, tag: str | None = None) -> torch.Tensor:
        tt = self._tt
        devs = tt.get_device_tensors(tensor)
        src = devs[0] if len(devs) > 0 else tensor
        host = tt.to_torch(src)
        if not isinstance(host, torch.Tensor):
            host = torch.as_tensor(host)
        if tag is not None:
            nbytes = int(host.numel() * host.element_size())
            self.stats["d2h_bytes"] += nbytes
            self.stats[f"{tag}_d2h_bytes"] += nbytes
        return host

    def _register_shadow_bytes(self, host: torch.Tensor) -> None:
        self.stats["shadow_d2h_bytes"] += int(host.numel() * host.element_size())

    @staticmethod
    def _release(temps: list) -> None:
        for t in reversed(temps):
            if t is None:
                continue
            try:
                fn = getattr(t, "deallocate", None)
                if fn is not None:
                    fn(True)
            except Exception:
                pass
        temps.clear()

    def reset(self) -> None:
        for li in GLOBAL_LAYERS:
            self.keystore[li].clear()
        if self._shadow_cpu is not None:
            self._shadow_cpu.reset()

    def should_use_sparse(self, *, total_tokens: int, chunk_start: int, n_real: int) -> bool:
        """Zero-regression gate: only body chunks past `min_ctx` use sparse global SDPA."""
        if total_tokens <= self.min_ctx:
            return False
        if chunk_start < self.min_ctx:
            return False
        if chunk_start + n_real >= total_tokens:
            return False  # Final prompt chunk ALWAYS runs exact Dense Global SDPA
        return True

    @staticmethod
    def _score_correlation(device_scores: torch.Tensor, cpu_scores: torch.Tensor) -> float:
        if device_scores.numel() < 2 or cpu_scores.numel() < 2:
            return 1.0
        a = device_scores.float().reshape(-1)
        b = cpu_scores.float().reshape(-1)
        n = min(a.numel(), b.numel())
        a, b = a[:n], b[:n]
        a = a - a.mean()
        b = b - b.mean()
        denom = float(torch.sqrt((a * a).sum() * (b * b).sum()))
        if denom == 0.0:
            # Constant score vectors: identical constants are a perfect match.
            return 1.0 if float((a * a).sum() + (b * b).sum()) == 0.0 else 0.0
        return float((a * b).sum() / denom)

    def _record_shadow(
        self,
        layer_idx: int,
        chunk_start: int,
        n_real: int,
        dev_blocks: list[int] | None,
        dev_scores: torch.Tensor | None,
        cpu_blocks: list[int] | None,
        cpu_scores: torch.Tensor | None,
    ) -> None:
        st = self.shadow_stats
        st["checks"] += 1
        exact = dev_blocks == cpu_blocks
        if exact:
            st["page_table_exact"] += 1
        else:
            st["mismatches"] += 1
        corr = None
        max_diff = None
        if dev_scores is not None and cpu_scores is not None:
            corr = self._score_correlation(dev_scores, cpu_scores)
            st["score_corr_sum"] += corr
            st["score_corr_n"] += 1
            if st["score_corr_min"] is None or corr < st["score_corr_min"]:
                st["score_corr_min"] = corr
            if dev_scores.numel() == cpu_scores.numel():
                max_diff = float((dev_scores.float() - cpu_scores.float()).abs().max().item())
                if st["score_abs_diff_max"] is None or max_diff > st["score_abs_diff_max"]:
                    st["score_abs_diff_max"] = max_diff
        mismatch = (not exact) or (corr is not None and corr < 0.999)
        if mismatch:
            msg = (
                f"MUSE_TP2_LIGHTNING_INDEXER_SHADOW mismatch layer={layer_idx} "
                f"chunk_start={chunk_start} n_real={n_real} "
                f"device_blocks={None if dev_blocks is None else len(dev_blocks)} "
                f"cpu_blocks={None if cpu_blocks is None else len(cpu_blocks)} "
                f"page_table_exact={exact} score_corr={corr} max_abs_score_diff={max_diff}"
            )
            st["mismatch_log"].append(msg)
            print(msg, flush=True)
        elif dev_blocks is not None:
            print(
                f"MUSE_TP2_LIGHTNING_INDEXER_SHADOW par ok layer={layer_idx} "
                f"chunk_start={chunk_start} pages={len(dev_blocks)} score_corr={corr}",
                flush=True,
            )

    def shadow_summary(self) -> dict[str, Any]:
        st = dict(self.shadow_stats)
        n = st.get("score_corr_n", 0)
        st["score_corr_mean"] = (st["score_corr_sum"] / n) if n else None
        st.pop("mismatch_log", None)
        return st

    # ------------------------------------------------------------------ device path
    def update_and_select_device_with_scores(
        self,
        layer_idx: int,
        normed_x_tt,
        *,
        total_tokens: int,
        chunk_start: int,
        n_real: int,
        query_stride: int = QUERY_STRIDE,
    ) -> tuple[list[int] | None, torch.Tensor | None]:
        """On-device update + selection; returns `(blocks, page_scores)` (scores are host f32 `[P]`)."""
        if layer_idx not in self._wq or total_tokens <= self.min_ctx:
            return None, None
        tt = self._tt
        rows = int(normed_x_tt.shape[2])
        n_real = int(n_real)
        if n_real <= 0 or n_real > rows:
            raise ValueError(f"n_real={n_real} out of bounds for normed_x_tt rows={rows}")
        if rows % 32 != 0:
            raise ValueError(f"normed_x_tt rows={rows} must be a multiple of 32 (TILE_LAYOUT)")

        temps: list = []
        try:
            self.stats["calls"] += 1
            H = self._hidden_size
            wq_w, wk_w, ww_w = self._wq[layer_idx], self._wk[layer_idx], self._ww[layer_idx]

            def linear(x, w, *, out_dtype):
                ck = self._matmul_ck if out_dtype == self._bf16 else self._score_ck
                out = tt.linear(
                    x,
                    w,
                    dtype=out_dtype,
                    memory_config=tt.DRAM_MEMORY_CONFIG,
                    compute_kernel_config=ck,
                )
                temps.append(out)
                return out

            # ---- K projection + 64-token page pooling on-device -------------------
            if self.weight_dtype_name == "bfp8":
                x_k = tt.typecast(normed_x_tt, tt.bfloat8_b)
                temps.append(x_k)
            else:
                x_k = normed_x_tt
            k_raw = linear(x_k, wk_w, out_dtype=self._bf16)  # [1,1,rows,256]
            k_flat = tt.reshape(k_raw, (1, 1, rows * NUM_KV_HEADS, HEAD_DIM))
            temps.append(k_flat)
            k_norm = tt.rms_norm(
                k_flat,
                weight=None,
                epsilon=RMS_NORM_EPS,
                compute_kernel_config=self._norm_ck,
            )
            temps.append(k_norm)

            n_full = n_real // PAGE_SIZE
            rem = n_real % PAGE_SIZE
            pages = self.keystore[layer_idx]
            if n_full > 0:
                full_tokens = n_full * PAGE_SIZE
                if full_tokens != rows:
                    k_full_flat = tt.slice(
                        k_norm, [0, 0, 0, 0], [1, 1, full_tokens * NUM_KV_HEADS, HEAD_DIM]
                    )
                    temps.append(k_full_flat)
                else:
                    k_full_flat = k_norm
                k_tok = tt.reshape(k_full_flat, (1, 1, full_tokens, NUM_KV_HEADS * HEAD_DIM))
                temps.append(k_tok)
                k_pages4 = tt.reshape(k_tok, (1, n_full, PAGE_SIZE, NUM_KV_HEADS * HEAD_DIM))
                temps.append(k_pages4)
                k_mean = tt.mean(k_pages4, dim=2, keepdim=False)  # [1, n_full, 256]
                temps.append(k_mean)
                host_pages = self._to_host(k_mean, tag="page_keys").reshape(n_full, NUM_KV_HEADS, HEAD_DIM)
                pages.append(host_pages.to(torch.bfloat16))
            if rem > 0:
                row0 = n_full * PAGE_SIZE * NUM_KV_HEADS
                rem_rows = rem * NUM_KV_HEADS
                # End at a TILE-height boundary (<= padded k_norm rows) so the device slice never
                # relies on unaligned row-end padding; trim to rem_rows in the tiny D2H tensor.
                row1 = min(((n_real * NUM_KV_HEADS + 31) // 32) * 32, rows * NUM_KV_HEADS)
                k_rem_flat = tt.slice(k_norm, [0, 0, row0, 0], [1, 1, row1, HEAD_DIM])
                temps.append(k_rem_flat)
                host_rem = self._to_host(k_rem_flat, tag="page_keys").reshape(-1, HEAD_DIM)[:rem_rows]
                host_rem = host_rem.reshape(rem, NUM_KV_HEADS, HEAD_DIM)
                k_rem_page = host_rem.mean(dim=0, keepdim=True).to(torch.bfloat16)
                pages.append(k_rem_page)

            # ---- CPU shadow path (diagnostic mode; D2H of full normed_x expected) --
            cpu_blocks: list[int] | None = None
            cpu_scores: torch.Tensor | None = None
            if self._shadow_cpu is not None:
                x_shadow_host = self._to_host(normed_x_tt, tag=None)
                self._register_shadow_bytes(x_shadow_host)
                x_shadow = x_shadow_host.to(torch.bfloat16).reshape(-1, H)
                cpu_blocks, cpu_scores = self._shadow_cpu.update_and_select_with_scores(
                    layer_idx,
                    x_shadow,
                    total_tokens=total_tokens,
                    chunk_start=chunk_start,
                    n_real=n_real,
                    query_stride=query_stride,
                )

            if not self.should_use_sparse(total_tokens=total_tokens, chunk_start=chunk_start, n_real=n_real):
                if self._shadow_cpu is not None:
                    self._record_shadow(
                        layer_idx, chunk_start, n_real, None, None, cpu_blocks, cpu_scores
                    )
                return None, None

            self.stats["sparse_calls"] += 1
            num_cur_blocks = math.ceil(n_real / PAGE_SIZE)
            all_k = torch.cat(pages, dim=0)
            past_k = all_k[:-num_cur_blocks] if num_cur_blocks > 0 else all_k
            num_past_blocks = int(past_k.shape[0])
            scores_host: torch.Tensor | None
            if num_past_blocks == 0:
                scores_host = torch.empty((0,), dtype=torch.float32)
                blocks = select_compacted_blocks(
                    scores_host,
                    num_past_blocks=0,
                    num_cur_blocks=num_cur_blocks,
                    sink_blocks=self.sink_blocks,
                    topk_blocks=self.topk_blocks,
                    tail_blocks=self.tail_blocks,
                )
            else:
                P = num_past_blocks
                P_pad = ((P + 31) // 32) * 32
                past_pad = torch.zeros((P_pad, NUM_KV_HEADS, HEAD_DIM), dtype=torch.float32)
                past_pad[:P] = past_k.to(torch.float32)
                k_mat_tt = []
                for g in range(NUM_KV_HEADS):
                    # B_g = K_pages[:, g, :].T -> [1, 1, 128, P_pad]
                    b_g = past_pad[:, g, :].transpose(0, 1).contiguous().reshape(1, 1, HEAD_DIM, P_pad)
                    t_bg = self._upload_activation(b_g, dtype=self._f32)
                    k_mat_tt.append(t_bg)
                    temps.append(t_bg)

                # ---- Q projection + stride-sample on-device ---------------------
                q_slice = tt.slice(
                    normed_x_tt,
                    [0, 0, 0, 0],
                    [1, 1, n_real, H],
                    [1, 1, query_stride, 1],
                )
                temps.append(q_slice)
                # Strided TILE slice takes the RM path; retile before the Q linear.
                if hasattr(tt, "to_layout"):
                    q_slice_tile = tt.to_layout(q_slice, tt.TILE_LAYOUT)
                    temps.append(q_slice_tile)
                    q_slice = q_slice_tile
                qn = int(q_slice.shape[2])
                expected_qn = math.ceil(n_real / query_stride)
                if qn != expected_qn:
                    raise RuntimeError(
                        f"device query slice returned {qn} query rows, expected {expected_qn}"
                    )
                if self.weight_dtype_name == "bfp8":
                    x_q = tt.typecast(q_slice, tt.bfloat8_b)
                    temps.append(x_q)
                else:
                    x_q = q_slice
                q_raw = linear(x_q, wq_w, out_dtype=self._bf16)  # [1,1,qn,1024]
                q_flat = tt.reshape(q_raw, (1, 1, qn * NUM_Q_HEADS, HEAD_DIM))
                temps.append(q_flat)
                q_norm_flat = tt.rms_norm(
                    q_flat,
                    weight=None,
                    epsilon=RMS_NORM_EPS,
                    compute_kernel_config=self._norm_ck,
                )
                temps.append(q_norm_flat)
                q_norm = tt.reshape(q_norm_flat, (1, 1, qn, NUM_Q_HEADS * HEAD_DIM))
                temps.append(q_norm)
                if getattr(q_norm, "dtype", self._f32) != self._f32:
                    q_f32 = tt.typecast(q_norm, self._f32)
                    temps.append(q_f32)
                else:
                    q_f32 = q_norm

                # Head-importance gates: tiny [qn, 32] projection, softplus on host fp32.
                w_raw = linear(x_q, ww_w, out_dtype=self._bf16)  # [1,1,qn,32]
                w_host = self._to_host(w_raw, tag="w_gates").reshape(qn, 32)
                w_host = w_host[:, :NUM_Q_HEADS].to(torch.float32)
                gates = F.softplus(w_host)  # [qn, 8]
                gate_tt = []
                for h in range(NUM_Q_HEADS):
                    g_col = gates[:, h].reshape(1, 1, qn, 1).contiguous()
                    t_gc = self._upload_activation(g_col, dtype=self._f32)
                    gate_tt.append(t_gc)
                    temps.append(t_gc)

                # ---- Per-head score chain on-device ----------------------------
                acc = None
                scale = math.sqrt(HEAD_DIM)
                for h in range(NUM_Q_HEADS):
                    g = h // GQA_GROUP
                    q_h = tt.slice(
                        q_f32,
                        [0, 0, 0, h * HEAD_DIM],
                        [1, 1, qn, (h + 1) * HEAD_DIM],
                    )
                    temps.append(q_h)
                    dots = linear(q_h, k_mat_tt[g], out_dtype=self._f32)  # [1,1,qn,P_pad]
                    dots_scaled = tt.divide(dots, float(scale))
                    temps.append(dots_scaled)
                    sp = tt.softplus(dots_scaled, beta=1.0, threshold=20.0)
                    temps.append(sp)
                    weighted = tt.multiply(sp, gate_tt[h])
                    temps.append(weighted)
                    if acc is None:
                        acc = weighted
                    else:
                        acc = tt.add(acc, weighted)
                        temps.append(acc)
                scores_tt = tt.max(acc, dim=2, keepdim=False)  # [1,1,P_pad]
                temps.append(scores_tt)
                scores_host_pad = self._to_host(scores_tt, tag="scores").reshape(-1)
                scores_host = scores_host_pad[:P].to(torch.float32)
                blocks = select_compacted_blocks(
                    scores_host,
                    num_past_blocks=num_past_blocks,
                    num_cur_blocks=num_cur_blocks,
                    sink_blocks=self.sink_blocks,
                    topk_blocks=self.topk_blocks,
                    tail_blocks=self.tail_blocks,
                )
            validate_compacted_blocks(
                blocks,
                num_past_blocks=num_past_blocks,
                num_cur_blocks=num_cur_blocks,
                sink_blocks=self.sink_blocks,
                topk_blocks=self.topk_blocks,
                tail_blocks=self.tail_blocks,
            )
            if self._shadow_cpu is not None:
                self._record_shadow(
                    layer_idx, chunk_start, n_real, blocks, scores_host, cpu_blocks, cpu_scores
                )
            return blocks, scores_host
        finally:
            self._release(temps)

    def update_and_select_device(
        self,
        layer_idx: int,
        normed_x_tt,
        *,
        total_tokens: int,
        chunk_start: int,
        n_real: int,
        query_stride: int = QUERY_STRIDE,
    ) -> list[int] | None:
        """On-device update; returns compacted block IDs or `None` for dense SDPA."""
        blocks, _ = self.update_and_select_device_with_scores(
            layer_idx,
            normed_x_tt,
            total_tokens=total_tokens,
            chunk_start=chunk_start,
            n_real=n_real,
            query_stride=query_stride,
        )
        return blocks
