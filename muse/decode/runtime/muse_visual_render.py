"""Consume Muse image and video tensors from the private vLLM render service."""

from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
import json

import torch
from vllm.entrypoints.scale_out.token_in_token_out.mm_features import mm_kwargs_from_features
from vllm.entrypoints.scale_out.token_in_token_out.protocol import GenerateRequest

from muse_visual_handoff import plan_visual_handoff, rtx_visual_features

MEDIA_TOKEN_IDS = {"image": 200092, "video": 200091}


class VisionRowCache:
    """Bounded CPU cache scoped to one encoder and a request cache salt."""

    def __init__(self, budget_bytes: int):
        if budget_bytes < 0:
            raise ValueError("vision cache budget must be nonnegative")
        self.budget_bytes = budget_bytes
        self.used_bytes = 0
        self.rows: OrderedDict[bytes, torch.Tensor] = OrderedDict()

    @staticmethod
    def key(groups: list[torch.Tensor], cache_salt: str | None) -> bytes:
        # Keep shape, dtype and group boundaries in the digest. The ordered
        # pixel bytes make a frame reversal or a different image miss.
        layout = [(list(group.shape), str(group.dtype)) for group in groups]
        digest = sha256(json.dumps([cache_salt, layout], separators=(",", ":")).encode())
        for group in groups:
            raw = group.contiguous().view(torch.uint8).numpy()
            digest.update(memoryview(raw).cast("B"))
        return digest.digest()

    def get(self, key: bytes) -> torch.Tensor | None:
        rows = self.rows.get(key)
        if rows is not None:
            self.rows.move_to_end(key)
        return rows

    def put(self, key: bytes, rows: torch.Tensor) -> None:
        size = rows.nbytes
        if size > self.budget_bytes:
            return
        previous = self.rows.pop(key, None)
        if previous is not None:
            self.used_bytes -= previous.nbytes
        while self.used_bytes + size > self.budget_bytes:
            _, old = self.rows.popitem(last=False)
            self.used_bytes -= old.nbytes
        self.rows[key] = rows
        self.used_bytes += size


@dataclass
class RenderedVision:
    request: GenerateRequest
    positions: list[int]
    rows: torch.Tensor
    encoder_cache_hit: bool = False

    def handoff(self, *, model: str, encoder_revision: str, block_tokens: int):
        return plan_visual_handoff(
            self.request.token_ids,
            self.positions,
            self.rows.view(torch.uint8).numpy().tobytes(),
            model=model,
            encoder_revision=encoder_revision,
            cache_salt=self.request.cache_salt or "",
            block_tokens=block_tokens,
            hidden_size=self.rows.shape[1],
        )

    def rtx_request(self, handoff, *, model: str, handoff_id: str) -> dict:
        """Use the original rendered sampling and reasoning settings for decode."""
        if handoff.prefix_tokens <= 0:
            raise ValueError("the rendered prompt has no aligned TT prefix")
        return {
            **self.request.model_dump(mode="json", exclude_none=True),
            "model": model,
            "features": rtx_visual_features(
                handoff,
                hidden_size=self.rows.shape[1],
                recovery_positions=tuple(pos for pos in self.positions if pos < handoff.prefix_tokens),
            ),
            "output_mode": "tokens",
            "cache_salt": handoff.cache_salt,
            "kv_transfer_params": {
                "muse_tt_handoff": handoff_id,
                "n_tokens": handoff.prefix_tokens,
                "visual_cache_salt": handoff.cache_salt,
            },
        }


@torch.inference_mode()
def encode_rendered_vision(
    rendered: dict, encoder, *, hidden_size: int = 6656, cache: VisionRowCache | None = None,
) -> RenderedVision:
    """Encode the renderer's pixels once and keep its canonical token sequence."""
    request = GenerateRequest.model_validate(rendered)
    features = request.features
    if features is None or not features.mm_placeholders:
        raise ValueError("the Muse renderer returned no media")
    if set(features.mm_placeholders) - MEDIA_TOKEN_IDS.keys():
        raise ValueError("Muse visual prefill accepts only rendered images and videos")
    if request.kv_transfer_params is not None or request.ec_transfer_params is not None:
        raise ValueError("the Muse router manages transfer parameters")

    # vLLM groups the wire entries by modality. Restore request order before
    # encoding, since a video can precede an image or occur in an earlier turn.
    items = mm_kwargs_from_features(features)
    ordered = []
    for modality, ranges in features.mm_placeholders.items():
        ordered.extend(
            (span.offset, span.length, modality, item)
            for span, item in zip(ranges, items[modality], strict=True)
        )
    ordered.sort(key=lambda item: item[0])
    positions = []
    groups = []
    for offset, length, modality, item in ordered:
        if item is None:
            raise ValueError("the Muse renderer omitted pixels")
        token_id = MEDIA_TOKEN_IDS[modality]
        span_positions = [
            i for i in range(offset, min(offset + length, len(request.token_ids)))
            if request.token_ids[i] == token_id
        ]
        size = item[f"{modality}_feature_sizes"].data
        pixels = item[f"{modality}_pixel_values"].data
        if (
            offset + length > len(request.token_ids)
            or not isinstance(size, torch.Tensor) or size.numel() != 1
            or not span_positions or len(span_positions) != size.item()
        ):
            raise ValueError(f"Muse {modality} span disagrees with its expanded prompt")
        if not isinstance(pixels, torch.Tensor) or pixels.ndim != (3 if modality == "image" else 4):
            raise ValueError(f"invalid Muse {modality} pixel tensor")
        positions.extend(span_positions)
        groups.extend([pixels] if modality == "image" else pixels.unbind(0))

    expected = [i for i, token in enumerate(request.token_ids) if token in MEDIA_TOKEN_IDS.values()]
    if positions != expected:
        raise ValueError("the rendered Muse request did not cover every visual token")

    key = None
    if cache is not None:
        key = cache.key(groups, request.cache_salt)
        cached = cache.get(key)
        if cached is not None:
            if cached.shape != (len(positions), hidden_size):
                raise ValueError("cached Muse vision rows do not match the expanded prompt")
            return RenderedVision(request, positions, cached, encoder_cache_hit=True)

    rows = encoder(groups)
    if (
        rows.shape != (len(positions), hidden_size) or rows.dtype != torch.bfloat16
        or rows.device.type != "cpu" or not torch.isfinite(rows).all().item()
    ):
        raise ValueError("Muse visual encoder returned invalid BF16 rows")
    rows = rows.contiguous()
    if cache is not None and key is not None:
        cache.put(key, rows)
    return RenderedVision(request, positions, rows)
