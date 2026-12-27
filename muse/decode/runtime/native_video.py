"""Use the Muse checkpoint's frame selection with vLLM's video transport."""

import math

import torch


BACKEND = "muse-native"


def frame_indices(total: int, source_fps: float, *, fps: float, cap: int, temporal: int) -> list[int]:
    """Match the checkpoint's endpoint-inclusive, whole-group sampling."""
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("Muse video needs valid source FPS")
    if total < 1:
        raise ValueError("Muse video needs at least one decodable frame")
    count = min(int(total * fps / source_fps), cap, total)
    count = min(max(temporal, (count // temporal) * temporal), total)
    return torch.linspace(0, total - 1, count).long().tolist()


def register_native_video_loader(config: dict) -> dict:
    """Register a byte-video loader and return the renderer's media I/O settings."""
    from vllm.multimodal.video import VIDEO_LOADER_REGISTRY, VideoBackend

    fps = float(config["fps"])
    cap = int(config["num_frames"])
    temporal = int(config["temporal_patch_size"])
    if not math.isfinite(fps) or fps <= 0 or temporal < 1 or cap < temporal:
        raise ValueError("Invalid Muse video sampling configuration")

    @VIDEO_LOADER_REGISTRY.register(BACKEND)
    class MuseVideoBackend(VideoBackend):
        @classmethod
        def compute_frames_index_to_sample(cls, source, target, **kwargs):
            return frame_indices(source.total_frames_num, source.original_fps, fps=fps, cap=cap, temporal=temporal)

        @classmethod
        def load_bytes(cls, data, **kwargs):
            frames, metadata = super().load_bytes(data, **kwargs)
            # The pinned Muse renderer expects NHWC NumPy arrays. TorchCodec
            # returns a CPU tensor in that layout, so share its storage.
            if isinstance(frames, torch.Tensor):
                frames = frames.numpy()
            return frames, metadata

    # Keep VideoMediaIO's default frame limit on base64 JPEG sequences. The
    # loader overrides frame selection only for encoded video bytes.
    return {"video": {"video_backend": BACKEND, "backend": "torchcodec"}}
