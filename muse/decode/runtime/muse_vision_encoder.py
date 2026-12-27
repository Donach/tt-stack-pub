"""Muse Glimmer vision encoder for the checkpoint's packed INT4/INT8 tower."""

import json

import torch
from torch import nn
from safetensors import safe_open
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm, MuseGlimmerVisionAdapter, MuseGlimmerVisionModel,
    MuseGlimmerVisionRotaryEmbedding, eager_attention_forward,
    ALL_ATTENTION_FUNCTIONS,
)


def unpack_int4(packed):
    assert packed.dtype is torch.uint8 and packed.ndim == 2
    return torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)


def apply_quant(codes, scale, minimum=None):
    rows, cols = codes.shape
    assert scale.dtype is torch.float16 and cols % 32 == 0
    assert scale.shape == (rows, cols // 32)
    result = codes.float().view(rows, cols // 32, 32) * scale.float()[..., None]
    if minimum is not None:
        assert minimum.dtype is torch.float16 and minimum.shape == scale.shape
        result += minimum.float()[..., None]
    return result.view(rows, cols).to(torch.bfloat16)


def patchify_group(pixels: torch.Tensor, patch: int, temporal: int):
    channels, height, width = pixels.shape
    if channels not in (3, temporal * 3) or height % patch or width % patch:
        raise ValueError("invalid Muse vision patch group")
    frames = pixels.reshape(-1, 3, height, width)
    if channels == 3:
        frames = frames.expand(temporal, -1, -1, -1)
    patches = frames.unfold(2, patch, patch).unfold(3, patch, patch)
    # The checkpoint's Transformers processors pack each patch in temporal,
    # channel, row, column order, including repeated frames for still images.
    packed = patches.permute(2, 3, 0, 1, 4, 5).reshape(-1, 3 * temporal * patch**2)
    return packed, (1, height // patch, width // patch)


def cpu_vision_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    # AVX2 hosts lack native BF16 dot products. The eager AV matmul falls
    # back to a scalar loop for large patch groups. Keep eager's BF16
    # score, probability, and output rounding around the FP32 GEMM.
    if query.device.type != "cpu" or query.dtype != torch.bfloat16:
        return eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout, **kwargs)
    scores = (query.float() @ key.float().transpose(-1, -2)).to(query.dtype) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = nn.functional.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    weights = nn.functional.dropout(weights, p=dropout, training=module.training)
    output = (weights.float() @ value.float()).to(query.dtype)
    return output.transpose(1, 2).contiguous(), weights


class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.vision_tower = MuseGlimmerVisionModel._from_config(
            config.vision_config, attn_implementation="eager",
        )
        self.vision_adapter = MuseGlimmerVisionAdapter(config)
        self.vision_projection = nn.Linear(
            config.projector_hidden_size, config.text_config.hidden_size, bias=False,
        )
        self.perception_emb_norm = MuseGlimmerRMSNorm(
            eps=config.text_config.rms_norm_eps, with_scale=False,
        )

    def forward(self, groups):
        patch = self.vision_tower.config.patch_size
        temporal = self.vision_tower.config.patch_temporal
        patch_vectors, grids = [], []
        for image_or_group in groups:
            patches, grid = patchify_group(image_or_group, patch, temporal)
            patch_vectors.append(patches)
            grids.append(grid)
        features = self.vision_tower(
            pixel_values=torch.cat(patch_vectors), grid_thw=torch.tensor(grids),
        ).last_hidden_state
        return self.perception_emb_norm(self.vision_projection(self.vision_adapter(features)))


def load_vision_encoder(root, *, cpu_attention=False):
    raw = json.loads((root / "config.json").read_text())
    raw.pop("quantization_config")
    # HF names the axial vision RoPE explicitly. The published checkpoint calls
    # it "default"; the pinned vLLM encoder always builds 2D axial RoPE.
    rope = raw["vision_config"]["rope_parameters"]
    assert rope == {"rope_theta": 10000.0, "rope_type": "default"}
    rope["rope_type"] = "axial"
    config = MuseGlimmerConfig.from_dict(raw)
    with torch.device("meta"):
        encoder = Encoder(config)
    encoder.vision_tower.rotary_emb = MuseGlimmerVisionRotaryEmbedding(config.vision_config)
    seen, counts, weights = set(), {"int4": 0, "int8": 0, "bf16": 0}, {}
    assert unpack_int4(torch.tensor([[0xA3]], dtype=torch.uint8)).tolist() == [[3, 10]]
    with safe_open(root / "model-00004-of-00004.safetensors", framework="pt", device="cpu") as shard:
        keys = set(shard.keys())
        for name, parameter in encoder.named_parameters():
            key = "model." + name
            if key + "_packed" in keys:
                packed = shard.get_tensor(key + "_packed")
                scale = shard.get_tensor(key + "_scale")
                minimum = shard.get_tensor(key + "_min")
                codes = unpack_int4(packed)
                weight = apply_quant(codes, scale, minimum)
                assert weight[0, :32].equal((codes[0, :32].float() * scale[0, 0].float() + minimum[0, 0].float()).bfloat16())
                seen.update((key + "_packed", key + "_scale", key + "_min"))
                counts["int4"] += 1
            elif key + "_scale" in keys:
                codes = shard.get_tensor(key)
                assert codes.dtype is torch.int8
                scale = shard.get_tensor(key + "_scale")
                weight = apply_quant(codes, scale)
                assert weight[0, :32].equal((codes[0, :32].float() * scale[0, 0].float()).bfloat16())
                seen.update((key, key + "_scale"))
                counts["int8"] += 1
            else:
                weight = shard.get_tensor(key)
                assert weight.dtype is torch.bfloat16
                seen.add(key)
                counts["bf16"] += 1
            assert weight.shape == parameter.shape, (key, weight.shape, parameter.shape)
            weights[name] = weight
        assert seen == keys, sorted(keys - seen)
    encoder.load_state_dict(weights, assign=True, strict=True)
    assert counts["int4"] == 200 and counts["int8"] == 100
    if cpu_attention:
        ALL_ATTENTION_FUNCTIONS.register("muse_cpu_attention", cpu_vision_attention)
        encoder.vision_tower.config._attn_implementation = "muse_cpu_attention"
    return encoder.eval(), config, counts
