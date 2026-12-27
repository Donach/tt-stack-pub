"""Plan the TT prefix and RTX tail from trusted, expanded Muse vision input."""

from bisect import bisect_left
from dataclasses import dataclass
from hashlib import sha256
import json


@dataclass(frozen=True)
class VisualHandoff:
    prefix_tokens: int
    tt_rows: bytes
    rtx_positions: tuple[int, ...]
    rtx_rows: bytes
    cache_salt: str


def plan_visual_handoff(
    token_ids: list[int],
    positions: list[int],
    bf16_rows: bytes,
    *,
    model: str,
    encoder_revision: str,
    cache_salt: str,
    block_tokens: int,
    hidden_size: int = 6656,
    media_token_ids: frozenset[int] = frozenset((200092, 200091)),
) -> VisualHandoff:
    """Split normalized rows at the aligned KV boundary, retaining absolute RTX positions."""
    expected_positions = [index for index, token in enumerate(token_ids) if token in media_token_ids]
    row_bytes = hidden_size * 2
    if not expected_positions or positions != expected_positions:
        raise ValueError("vision positions do not match the expanded prompt")
    if row_bytes <= 0 or len(bf16_rows) != len(positions) * row_bytes:
        raise ValueError("BF16 rows do not match the expanded prompt")
    if block_tokens < 1:
        raise ValueError("visual handoff requires aligned RTX cache blocks")
    prefix_tokens = ((len(token_ids) - 1) // block_tokens) * block_tokens
    prefix_rows = bisect_left(positions, prefix_tokens)
    split = prefix_rows * row_bytes

    # Scope the full request, even when the imported prefix ends before the
    # first visual row or RTX has no visual rows left to compute.
    identity = json.dumps(
        ["muse-vision-bf16-v1", model, encoder_revision, cache_salt, hidden_size, positions],
        separators=(",", ":"),
    ).encode()
    digest = sha256(identity)
    digest.update(bf16_rows)
    return VisualHandoff(
        prefix_tokens=prefix_tokens,
        tt_rows=bf16_rows[:split],
        rtx_positions=tuple(positions[prefix_rows:]),
        rtx_rows=bf16_rows[split:],
        cache_salt=digest.hexdigest(),
    )


def rtx_visual_features(
    handoff: VisualHandoff,
    *,
    hidden_size: int = 6656,
    recovery_positions: tuple[int, ...] = (),
) -> dict | None:
    """Serialize sparse visual spans for vLLM's trusted generate input.

    Include the imported positions when RTX may need to recompute them.
    Keep the KV boundary as a span boundary so normally only its suffix
    needs to be scheduled into the GPU encoder cache.
    """
    positions = recovery_positions + handoff.rtx_positions
    if not positions:
        return None

    import torch
    from vllm.entrypoints.scale_out.token_in_token_out.mm_serde import encode_mm_kwargs_item
    from vllm.multimodal.inputs import MultiModalFieldElem, MultiModalKwargsItem, MultiModalSharedField

    raw = bytearray(handoff.tt_rows if recovery_positions else b"")
    raw.extend(handoff.rtx_rows)
    rows = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(len(positions), hidden_size)
    hashes, placeholders, items = [], [], []
    span_start = 0
    for end in range(1, len(positions) + 1):
        if end < len(positions) and end != len(recovery_positions) and positions[end] == positions[end - 1] + 1:
            continue
        offset = positions[span_start]
        length = end - span_start
        # The request salt already covers all rows, widths, and positions.
        span_key = f"{handoff.cache_salt}:{offset}:{length}".encode()
        hashes.append(sha256(span_key).hexdigest())
        placeholders.append({"offset": offset, "length": length})
        item = MultiModalKwargsItem({
            "embedding": MultiModalFieldElem(
                data=rows[span_start:end].clone(),
                field=MultiModalSharedField(batch_size=1),
            ),
        })
        items.append(encode_mm_kwargs_item(item))
        span_start = end
    return {
        "mm_hashes": {"prompt_embeds": hashes},
        "mm_placeholders": {"prompt_embeds": placeholders},
        "kwargs_data": {"prompt_embeds": items},
    }
