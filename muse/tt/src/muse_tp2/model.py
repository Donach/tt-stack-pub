"""52-layer TP=2 Muse Glimmer 1.5 30B model wrapper for 2x Blackhole P150a (mesh 1x2)."""
from __future__ import annotations

import numpy as np
import torch
import ttnn

from .ccl import str_to_dtype, tp2_compute_config
from .config import MuseTP2Config
from .layer import MuseTP2DecoderLayer, _centered_norm_weight, _get_col_stream_op, _mesh_replicated, _mesh_sharded
from .weights import PrefixStateView, cached_ttnn_tensor, resolve_tensor_cache_dir


def build_rope_cos_sin(head_dim: int, max_seq_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = (1.0 / (np.float32(theta) ** (np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim))))
    positions = np.arange(max_seq_len, dtype=np.float32)
    freqs = np.outer(positions, inv_freq)
    angles = np.concatenate((freqs, freqs), axis=-1).astype(np.float32, copy=False)
    cos = torch.from_numpy(np.cos(angles)).to(torch.bfloat16).reshape(1, 1, max_seq_len, head_dim).contiguous()
    sin = torch.from_numpy(np.sin(angles)).to(torch.bfloat16).reshape(1, 1, max_seq_len, head_dim).contiguous()
    return cos, sin


class MuseTP2Model:
    """TP=2 text-only Muse Glimmer 1.5 target model with sharded LM head & softcapping."""

    def __init__(
        self,
        mesh_device,
        cfg: MuseTP2Config,
        state_dict: dict[str, torch.Tensor],
        *,
        max_rope_len: int = 8192,
    ):
        self.mesh_device = mesh_device
        self.cfg = cfg
        self.banners = cfg.flags.log_banners()

        self.max_rope_len = max_rope_len
        cos, sin = build_rope_cos_sin(cfg.head_dim, max_rope_len, cfg.rope_theta)
        self.rope_cos = _mesh_replicated(mesh_device, cos, ttnn.bfloat16)
        self.rope_sin = _mesh_replicated(mesh_device, sin, ttnn.bfloat16)

        tag = f"target_{cfg.flags.attn_dtype}_{cfg.flags.mlp_dtype}_{cfg.flags.lm_head_dtype}_cs{int(cfg.flags.decode_col_stream)}"
        cache_dir = resolve_tensor_cache_dir(state_dict, tp_size=cfg.tp_size, tag=tag)
        if cache_dir is not None:
            print(f"MUSE_TP2_TENSOR_CACHE engaged: dir={cache_dir}", flush=True)

        self.layers: list[MuseTP2DecoderLayer] = []
        for idx in range(cfg.num_hidden_layers):
            prefix = f"model.language_model.layers.{idx}."
            self.layers.append(
                MuseTP2DecoderLayer(mesh_device, cfg, idx, PrefixStateView(state_dict, prefix), cache_dir=cache_dir)
            )

        # Final norm: weight-as-scale, NO +1 offset (matches vLLM MuseGlimmerModel.norm)
        self.final_norm_w = cached_ttnn_tensor(
            mesh_device,
            cache_dir,
            "final_norm",
            lambda: _mesh_replicated(
                mesh_device,
                state_dict["model.language_model.norm.weight"].to(torch.bfloat16).reshape(1, 1, 1, -1),
                ttnn.bfloat16,
            ),
        )
        # HiFi4 + fp32_dest_acc_en=True for RMSNorm variance (matches vLLM fp32 RMSNorm & mando2222 dflash2.py:19)
        self.norm_ck = tp2_compute_config(mesh_device, ttnn.bfloat16, fidelity_override="hifi4", fp32_acc=True, packer_l1_acc=False)

        lm_dtype = str_to_dtype(cfg.flags.lm_head_dtype)
        self.lm_head = cached_ttnn_tensor(
            mesh_device,
            cache_dir,
            "lm_head",
            lambda: _mesh_sharded(
                mesh_device,
                state_dict["lm_head.weight"].transpose(-2, -1).unsqueeze(0).unsqueeze(0),
                lm_dtype,
                shard_dim=-1,
            ),
        )
        self.lm_ck = tp2_compute_config(mesh_device, lm_dtype, fidelity_override=cfg.flags.prefill_fidelity)
        self._lm_col = None
        if cfg.flags.decode_col_stream:
            op = _get_col_stream_op(mesh_device, int(self.lm_head.shape[-2]), int(self.lm_head.shape[-1]), self.lm_head.dtype)
            if op is not None:
                self._lm_col = (
                    op,
                    cached_ttnn_tensor(mesh_device, cache_dir, "col_lm_head", lambda: op.weight_from_device(self.lm_head)),
                )

    def forward_hidden(
        self,
        hidden_states,
        *,
        is_decode: bool = False,
        kv_cache=None,
        page_table=None,
        chunk_start: int = 0,
        n_real_tokens: int | None = None,
        capture_layers: tuple[int, ...] | None = None,
        captured_out: dict[int, object] | None = None,
        verify_kvs: dict[int, tuple] | None = None,
        verify_attn_mask=None,
        kv_out: dict[int, tuple] | None = None,
        lightning_indexer=None,
        total_tokens: int = 0,
    ):
        seq_len = int(hidden_states.shape[2])
        if chunk_start == 0 and seq_len == self.max_rope_len:
            cos_slice, sin_slice = self.rope_cos, self.rope_sin
        else:
            cos_slice = ttnn.slice(self.rope_cos, [0, 0, chunk_start, 0], [1, 1, chunk_start + seq_len, self.cfg.head_dim])
            sin_slice = ttnn.slice(self.rope_sin, [0, 0, chunk_start, 0], [1, 1, chunk_start + seq_len, self.cfg.head_dim])
        rope = (cos_slice, sin_slice)
        cap_set = set(capture_layers) if capture_layers else None
        h = hidden_states
        for layer in self.layers:
            vkv = None
            if verify_kvs is not None and layer.layer_idx in verify_kvs:
                kh, vh = verify_kvs[layer.layer_idx]
                vkv = (kh, vh, verify_attn_mask)
            h_next = layer(
                h,
                rope if layer.uses_rope else None,
                is_decode=is_decode,
                kv_cache=kv_cache,
                page_table=page_table,
                chunk_start=chunk_start,
                n_real_tokens=n_real_tokens,
                verify_kv=vkv,
                kv_out=kv_out,
                lightning_indexer=lightning_indexer,
                total_tokens=total_tokens,
            )
            if h is not hidden_states and not (cap_set and captured_out is not None and layer.layer_idx in cap_set):
                h.deallocate(True)
            h = h_next
            # 1-indexed HF hidden_states[layer_idx + 1] convention (matches vLLM MuseGlimmerModel.forward)
            if cap_set and captured_out is not None and (layer.layer_idx + 1) in cap_set:
                captured_out[layer.layer_idx + 1] = h
        if cos_slice is not self.rope_cos:
            cos_slice.deallocate(True)
        if sin_slice is not self.rope_sin:
            sin_slice.deallocate(True)
        normed = ttnn.rms_norm(
            h,
            weight=self.final_norm_w,
            epsilon=self.cfg.rms_norm_eps,
            compute_kernel_config=self.norm_ck,
        )
        if h is not hidden_states and not (cap_set and captured_out is not None and self.cfg.num_hidden_layers in cap_set):
            h.deallocate(True)
        return normed

    def compute_logits(self, normed_hidden, *, raw: bool = False):
        m_dim = int(normed_hidden.shape[2])
        if self._lm_col is not None and m_dim <= 32:
            op, w_col = self._lm_col
            xl = ttnn.to_memory_config(normed_hidden, ttnn.L1_MEMORY_CONFIG)
            try:
                logits = op(xl, w_col, m_dim, out_memory_config=ttnn.DRAM_MEMORY_CONFIG)
            finally:
                xl.deallocate(True)
        else:
            logits = ttnn.linear(
                normed_hidden,
                self.lm_head,
                dtype=ttnn.bfloat16,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                compute_kernel_config=self.lm_ck,
            )
        if raw:
            return logits
        cap = self.cfg.final_logit_softcapping
        if cap > 0:
            scaled = ttnn.mul(logits, self.cfg.output_multiplier / cap)
            logits.deallocate(True)
            t = ttnn.tanh(scaled)
            scaled.deallocate(True)
            out = ttnn.mul(t, cap)
            t.deallocate(True)
            return out
        scaled = ttnn.mul(logits, self.cfg.output_multiplier)
        logits.deallocate(True)
        return scaled
