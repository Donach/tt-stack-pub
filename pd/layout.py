"""TT -> vLLM layout mapping, with every UNVERIFIED mapping as one config field.

Stream C's real TT dumps (QWEN36_PD_EXPORT, design §8.6 step 5) close these; until then the defaults are the
pdsplit assumptions. Each field is settable from ``kv_connector_extra_config["tt_layout"]`` (a dict), so a correction
is a config change, not a code change.

  kv_head_map     UNVERIFIED  TT (card, local head) -> HF KV head. Default: card c holds heads [c*nkv, (c+1)*nkv)
                              (ShardTensorToMesh dim=1, pdsplit.tt_block_to_tokens).
  gdn_vhead_map   UNVERIFIED  TT (card, local value head) -> HF value head. Default: card c holds
                              [c*nv/tp, (c+1)*nv/tp).
  conv_rows       UNVERIFIED  which of TT's K=4 conv rows are the GPU's kernel-1=3 rows, oldest first. Default
                              (1, 2, 3): the newest three (pdsplit.tt_gdn_to_gpu).
  conv_split      UNVERIFIED  per-card channel order of a TT conv row. Default "qkv": [q_local | k_local | v_local].
  rec_axes        UNVERIFIED  axis order of TT's per-head recurrent state. Default "kv": [d_k, d_v] (TT's
                              [Nv, Dk, Dv]). vLLM stores [nv, d_v, d_k] (MambaStateShapeCalculator.
                              gated_delta_net_state_shape), so "kv" is transposed on import and "vk" is not.
  k_fmt / v_fmt   from the manifest (bfp8_b / bfp4_b).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TTLayout:
    tt_cards: int = 2
    kv_heads: int = 4
    head_dim: int = 256
    gdn_k_heads: int = 16
    gdn_v_heads: int = 48
    gdn_dk: int = 128
    gdn_dv: int = 128
    conv_kernel: int = 4
    tt_conv_rows: int = 4
    kv_head_map: dict | None = None  # {"c,h": hf_head}; None = contiguous per card
    gdn_vhead_map: dict | None = None  # {"c,h": hf_vhead}; None = contiguous per card
    conv_rows: tuple = (1, 2, 3)
    conv_split: str = "qkv"
    rec_axes: str = "kv"
    plant: dict = field(default_factory=dict)  # test-only fault injection (must-fail): {"kv_token_shift": 1}, ...

    @classmethod
    def from_config(cls, d: dict | None, **geom) -> "TTLayout":
        kw = dict(geom)
        for k, v in (d or {}).items():
            if k not in cls.__dataclass_fields__:
                raise ValueError(f"unknown tt_layout field {k!r}")
            kw[k] = tuple(v) if k == "conv_rows" else v
        lay = cls(**kw)
        lay.validate()
        return lay

    def validate(self) -> None:
        if self.kv_heads % self.tt_cards or self.gdn_v_heads % self.tt_cards or self.gdn_k_heads % self.tt_cards:
            raise ValueError("TT card count must divide the head counts")
        if len(self.conv_rows) != self.conv_kernel - 1 or not all(0 <= r < self.tt_conv_rows for r in self.conv_rows):
            raise ValueError(f"conv_rows {self.conv_rows} must pick {self.conv_kernel - 1} of {self.tt_conv_rows}")
        if self.conv_split not in ("qkv",):
            raise ValueError(f"conv_split {self.conv_split!r} not supported")
        if self.rec_axes not in ("kv", "vk"):
            raise ValueError(f"rec_axes {self.rec_axes!r}")
        if sorted(self.kv_hf_heads()) != list(range(self.kv_heads)):
            raise ValueError("kv_head_map is not a permutation")
        if sorted(self.gdn_hf_vheads()) != list(range(self.gdn_v_heads)):
            raise ValueError("gdn_vhead_map is not a permutation")

    # -------------------------------------------------------------------------------------------------------
    @property
    def nkv_local(self) -> int:
        return self.kv_heads // self.tt_cards

    @property
    def nv_local(self) -> int:
        return self.gdn_v_heads // self.tt_cards

    def kv_hf_head(self, card: int, h: int) -> int:
        if self.kv_head_map is None:
            return card * self.nkv_local + h
        return int(self.kv_head_map[f"{card},{h}"])

    def kv_hf_heads(self) -> list[int]:
        return [self.kv_hf_head(c, h) for c in range(self.tt_cards) for h in range(self.nkv_local)]

    def gdn_hf_vhead(self, card: int, h: int) -> int:
        if self.gdn_vhead_map is None:
            return card * self.nv_local + h
        return int(self.gdn_vhead_map[f"{card},{h}"])

    def gdn_hf_vheads(self) -> list[int]:
        return [self.gdn_hf_vhead(c, h) for c in range(self.tt_cards) for h in range(self.nv_local)]

    # GPU rank views ------------------------------------------------------------------------------------------
    def gpu_kv_heads(self, tp: int, rank: int) -> list[int]:
        """HF KV heads held by GPU rank ``rank`` of ``tp`` (vLLM: contiguous; replicated when tp > kv_heads)."""
        if tp <= self.kv_heads:
            n = self.kv_heads // tp
            return list(range(rank * n, (rank + 1) * n))
        return [rank * self.kv_heads // tp]

    def kv_local_heads_for_card(self, card: int, tp: int, rank: int) -> dict[int, int]:
        """TT local head -> GPU local head, for the heads of ``card`` this GPU rank holds."""
        mine = self.gpu_kv_heads(tp, rank)
        out = {}
        for h in range(self.nkv_local):
            hf = self.kv_hf_head(card, h)
            if hf in mine:
                out[h] = mine.index(hf)
        return out

    def gpu_vheads(self, tp: int, rank: int) -> list[int]:
        n = self.gdn_v_heads // tp
        return list(range(rank * n, (rank + 1) * n))

    def conv_channels(self) -> tuple[int, int]:
        return self.gdn_k_heads * self.gdn_dk, self.gdn_v_heads * self.gdn_dv  # (key_dim, value_dim)
