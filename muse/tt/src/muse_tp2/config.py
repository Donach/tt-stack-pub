"""Configuration, TP=2 sharding geometry, and self-identifying lever flags for
Muse Glimmer 1.5 30B on 2x Tenstorrent Blackhole P150a (mesh 1x2).

Every active lever logs `<FLAG> engaged ...` per AGENTS.md so arms self-identify.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field


def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None or not v.strip():
        return default
    low = v.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value for {name}: {v!r}")


def _env_str(name: str, default: str) -> str:
    v = os.getenv(name)
    return v.strip().lower() if v is not None and v.strip() else default


def _env_int(name: str, default: int) -> int:
    v = os.getenv(name)
    return int(v) if v is not None and v.strip() else default


@dataclass(frozen=True)
class TP2LeverFlags:
    """Blackhole TP=2 optimization flags ported from our Qwen3.8 ladder."""

    mlp_dtype: str = "bfp4"          # bfp4 (default speed/quality) or bfp8 (lossless QAT-INT4)
    attn_dtype: str = "bfp8"         # bfp8 (default quality) or bfp4 (speed A/B)
    lm_head_dtype: str = "bfp8"      # bfp8 or bfp4
    kv_dtype: str = "hybrid"         # hybrid (bfp8 global / bf16 SWA), k8v4, bf16
    ar_bf8: bool = False             # Decode AR BF8 (traced BF16 AR measured 43us vs 53us BF8 on 2x P150a)
    ar_bf8_prefill: bool = False     # Prefill AR BF8 (native BF16 measured -7.14 ms/chunk faster at M=2048)
    prefill_bf8_act: bool = True     # Qwen R-2026-09-30-d8k16: bf8 in0 + KBLOCK=16
    prefill_kblock: int = 16         # Max in0_block_w for 2D multicast prefill matmul
    prefill_chunk: int = 2048        # Proven Blackhole anchor (chunk=4096 regressed in Phase 1b)
    prefill_fidelity: str = "auto"   # auto (LoFi for bf4, HiFi2 for bf8), lofi, hifi2
    sdpa_prefill_lofi: bool = True   # Qwen R-2026-09-28-sl: SDPA LoFi with fp32_dest_acc_en=False
    min_k_chunk: int = 64            # AGENTS.md trap: never k_chunk_size=32
    prefill_agmm: bool = False       # Fused AGMM (enable on hardware with fabric mesh)
    decode_mr: bool = True           # Multi-reader / 1D multicast decode matmuls
    decode_col_stream: bool = True   # Column-major bank stream decode (390-498 GB/s on Blackhole P150a)
    lightning_indexer: bool = False  # Opt-in >64k sparse global prefill (CPU reference path)
    lightning_indexer_device: bool = False  # On-device Blackhole indexer path (>64k)
    lightning_indexer_shadow: bool = False  # Run BOTH CPU reference + device paths, compare/log mismatches
    lightning_indexer_path: str = ""
    lightning_indexer_min_ctx: int = 65536
    lightning_indexer_dtype: str = "bf16"  # bf16 (parity default) or bfp8 (half device weight footprint)
    swa_exact_mode: str = "chunked_sdpa"   # chunked_sdpa (native exact sliding_window_size) or msa128 (legacy block-sparse)

    def __post_init__(self) -> None:
        if self.swa_exact_mode not in ("msa128", "chunked_sdpa"):
            raise ValueError(
                f"Invalid MUSE_TP2_SWA_EXACT_MODE={self.swa_exact_mode!r}; "
                "expected 'msa128' or 'chunked_sdpa'"
            )

    @classmethod
    def from_env(cls) -> "TP2LeverFlags":
        return cls(
            mlp_dtype=_env_str("MUSE_TP2_MLP_DTYPE", "bfp4"),
            attn_dtype=_env_str("MUSE_TP2_ATTN_DTYPE", "bfp8"),
            lm_head_dtype=_env_str("MUSE_TP2_LMHEAD_DTYPE", "bfp8"),
            kv_dtype=_env_str("MUSE_TP2_KV_DTYPE", "hybrid"),
            ar_bf8=_env_bool("MUSE_TP2_AR_BF8", False),
            ar_bf8_prefill=_env_bool("MUSE_TP2_AR_BF8_PREFILL", False),
            prefill_bf8_act=_env_bool("MUSE_TP2_PREFILL_BF8_ACT", True),
            prefill_kblock=_env_int("MUSE_TP2_PREFILL_KBLOCK", 16),
            prefill_chunk=_env_int("MUSE_TP2_PREFILL_CHUNK", 2048),
            prefill_fidelity=_env_str("MUSE_TP2_PREFILL_FIDELITY", "auto"),
            sdpa_prefill_lofi=_env_bool("MUSE_TP2_SDPA_PREFILL_LOFI", True),
            min_k_chunk=max(64, _env_int("MUSE_TP2_MIN_K_CHUNK", 64)),
            prefill_agmm=_env_bool("MUSE_TP2_PREFILL_AGMM", False),
            decode_mr=_env_bool("MUSE_TP2_DECODE_MR", True),
            decode_col_stream=_env_bool("MUSE_TP2_DECODE_COL_STREAM", True),
            lightning_indexer=_env_bool("MUSE_TP2_LIGHTNING_INDEXER", False),
            lightning_indexer_device=_env_bool("MUSE_TP2_LIGHTNING_INDEXER_DEVICE", False),
            lightning_indexer_shadow=_env_bool("MUSE_TP2_LIGHTNING_INDEXER_SHADOW", False),
            lightning_indexer_path=_env_str("MUSE_TP2_LIGHTNING_INDEXER_PATH", ""),
            lightning_indexer_min_ctx=_env_int("MUSE_TP2_LIGHTNING_INDEXER_MIN_CTX", 65536),
            lightning_indexer_dtype=_env_str("MUSE_TP2_LIGHTNING_INDEXER_DTYPE", "bf16"),
            swa_exact_mode=_env_str("MUSE_TP2_SWA_EXACT_MODE", "chunked_sdpa"),
        )

    @property
    def lightning_indexer_mode(self) -> str | None:
        """Resolved Lightning Indexer mode: 'shadow' | 'device' | 'cpu' | None."""
        if self.lightning_indexer_shadow:
            return "shadow"
        if self.lightning_indexer_device:
            return "device"
        if self.lightning_indexer:
            return "cpu"
        return None

    def log_banners(self) -> list[str]:
        banners = [
            f"MUSE_TP2_QUANT engaged: mlp={self.mlp_dtype} attn={self.attn_dtype} lm_head={self.lm_head_dtype} kv={self.kv_dtype}",
            f"MUSE_TP2_PREFILL engaged: chunk={self.prefill_chunk} bf8_act={int(self.prefill_bf8_act)} kblock={self.prefill_kblock} fid={self.prefill_fidelity} agmm={int(self.prefill_agmm)}",
        ]
        if self.ar_bf8 or self.ar_bf8_prefill:
            banners.append(
                f"MUSE_TP2_AR_BF8 engaged: decode={int(self.ar_bf8)} prefill={int(self.ar_bf8_prefill)} out=bfloat16"
            )
        if self.sdpa_prefill_lofi:
            banners.append(f"MUSE_TP2_SDPA_PREFILL_LOFI engaged: fp32_dest_acc_en=False min_k_chunk={self.min_k_chunk}")
        banners.append(f"MUSE_TP2_SWA_EXACT_MODE engaged: mode={self.swa_exact_mode}")
        if self.decode_mr:
            banners.append("MUSE_TP2_DECODE_MR engaged: 110c-1d-mcast")
        mode = self.lightning_indexer_mode
        if mode == "shadow":
            banners.append(
                f"MUSE_TP2_LIGHTNING_INDEXER_SHADOW engaged: mode=device+cpu_shadow "
                f"min_ctx={self.lightning_indexer_min_ctx} dtype={self.lightning_indexer_dtype}"
            )
        elif mode == "device":
            banners.append(
                f"MUSE_TP2_LIGHTNING_INDEXER_DEVICE engaged: mode=device "
                f"min_ctx={self.lightning_indexer_min_ctx} dtype={self.lightning_indexer_dtype}"
            )
        for b in banners:
            print(b, flush=True)
        return banners


@dataclass
class MuseTP2Config:
    """Muse Glimmer 1.5 30B text-LM config with TP=2 sharding invariants."""

    hidden_size: int = 6656
    intermediate_size: int = 19968
    num_hidden_layers: int = 52
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    vocab_size: int = 202048
    sliding_window: int = 2048
    max_position_embeddings: int = 1048576
    rope_theta: float = 500000.0
    rms_norm_eps: float = 1e-5
    post_norm_eps: float = 1e-8
    qk_scale_factor: float = 3.87
    output_multiplier: float = 0.19611613513818404
    final_logit_softcapping: float = 20.0
    tp_size: int = 2
    layer_types: tuple[str, ...] = ()
    layer_rope_theta: tuple[float, ...] = ()
    flags: TP2LeverFlags = field(default_factory=TP2LeverFlags.from_env)

    def __post_init__(self) -> None:
        if self.tp_size != 2:
            raise ValueError(f"MuseTP2Config requires tp_size=2 (got {self.tp_size})")
        for name, val in (
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("vocab_size", self.vocab_size),
        ):
            if val % self.tp_size != 0:
                raise ValueError(f"{name}={val} must be divisible by tp_size={self.tp_size}")
        if not self.layer_types:
            self.layer_types = tuple(
                "full_attention" if (i + 1) % 4 == 0 else "sliding_attention"
                for i in range(self.num_hidden_layers)
            )
        if not self.layer_rope_theta:
            self.layer_rope_theta = tuple(
                0.0 if lt == "full_attention" else self.rope_theta
                for lt in self.layer_types
            )

    @property
    def q_heads_per_chip(self) -> int:
        return self.num_attention_heads // self.tp_size

    @property
    def kv_heads_per_chip(self) -> int:
        return self.num_key_value_heads // self.tp_size

    @property
    def q_dim_per_chip(self) -> int:
        return self.q_heads_per_chip * self.head_dim

    @property
    def kv_dim_per_chip(self) -> int:
        return self.kv_heads_per_chip * self.head_dim

    @property
    def qkv_dim_per_chip(self) -> int:
        return self.q_dim_per_chip + 2 * self.kv_dim_per_chip

    @property
    def intermediate_per_chip(self) -> int:
        return self.intermediate_size // self.tp_size

    @property
    def vocab_per_chip(self) -> int:
        return self.vocab_size // self.tp_size

    @property
    def attention_scale(self) -> float:
        return self.qk_scale_factor / math.sqrt(self.head_dim)

    @classmethod
    def from_hf_dict(cls, raw: dict, flags: TP2LeverFlags | None = None) -> "MuseTP2Config":
        text = raw.get("text_config", raw)
        rope_params = text.get("rope_parameters") or {}
        return cls(
            hidden_size=int(text["hidden_size"]),
            intermediate_size=int(text["intermediate_size"]),
            num_hidden_layers=int(text["num_hidden_layers"]),
            num_attention_heads=int(text["num_attention_heads"]),
            num_key_value_heads=int(text["num_key_value_heads"]),
            head_dim=int(text["head_dim"]),
            vocab_size=int(text["vocab_size"]),
            sliding_window=int(text["sliding_window"]),
            max_position_embeddings=int(text.get("max_position_embeddings", 1048576)),
            rope_theta=float(rope_params.get("rope_theta", text.get("rope_theta", 500000.0))),
            rms_norm_eps=float(text["rms_norm_eps"]),
            post_norm_eps=float(text["post_norm_eps"]),
            qk_scale_factor=float(text["qk_scale_factor"]),
            output_multiplier=float(text["output_multiplier"]),
            final_logit_softcapping=float(text["final_logit_softcapping"]),
            layer_types=tuple(text["layer_types"]),
            layer_rope_theta=tuple(float(x) for x in text["layer_rope_theta"]),
            flags=flags or TP2LeverFlags.from_env(),
        )
