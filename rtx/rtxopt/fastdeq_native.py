"""Graph-capturable launcher for the prebuilt sm86 K8/bfp4 verify split.

Build libfastdeq_native.so next to this file (see fastdeq_native.cu). The caller
owns the feature flag, shape dispatch, split workspaces and merge.
"""
import ctypes
import os
from functools import lru_cache
from pathlib import Path

import torch

# RTXOPT_K8V4_FASTDEQ_ALL=1: every uniform q4 batch 1..8 (default: B8 only, the original FASTDEQ shape).
ALL = os.environ.get("RTXOPT_K8V4_FASTDEQ_ALL", "0") == "1"
# RTXOPT_K8V4_FASTDEQ_F16=1: sm86 FP16-acc QK+PV native split for both q=4 and q=1 (B1..8, ws_r=32).
F16 = os.environ.get("RTXOPT_K8V4_FASTDEQ_F16", "0") == "1"


@lru_cache(maxsize=1)
def _library():
    return ctypes.CDLL(str(Path(__file__).with_name("libfastdeq_native.so")))


@lru_cache(maxsize=4)
def _kernel(sym="fastdeq_launch_n"):
    fn = getattr(_library(), sym)
    ptr = ctypes.c_void_p
    i32 = ctypes.c_int
    fn.argtypes = [i32] + [ptr] * 6 + [ctypes.c_int64] * 3 + [i32] * 3 + [
        ctypes.c_float, i32, i32, ptr
    ]
    fn.restype = i32
    return fn


def supports(q, cache, bt, seq, q_len=4):
    """Check all layout restrictions without reading device data."""
    batch = seq.shape[0] if seq.ndim == 1 else -1
    return (
        (batch == 8 or ((ALL or F16) and 1 <= batch <= 8))
        and (q_len == 4 or (F16 and q_len == 1))
        and q.is_cuda and q.device == cache.device == bt.device == seq.device
        and q.dtype == torch.bfloat16 and q.shape == (q_len * batch, 6, 256)
        and q.stride(2) == 1 and q.stride(0) % 2 == q.stride(1) % 2 == 0
        and q.data_ptr() % 4 == 0
        and cache.dtype == torch.uint8 and cache.ndim == 4 and cache.shape[2:] == (1, 256)
        and cache.shape[1] > 0 and cache.shape[1] % 16 == 0 and cache.stride(3) == 1
        and cache.data_ptr() % 16 == cache.stride(0) % 16 == cache.stride(1) % 16 == 0
        and cache.stride(1) >= 400 and bt.dtype == torch.int32
        and bt.ndim == 2 and bt.shape[0] == batch and bt.stride(1) == 1
        and seq.dtype == torch.int32 and seq.shape == (batch,) and seq.stride(0) == 1
    )


def launch(q, cache, bt, seq, wo, wml, qk_scale, nsplit, min_chunk, q_len=4, f16=False):
    """Write FP32 split outputs using the same WO/WML layout as _attn_split_k8b4."""
    if not supports(q, cache, bt, seq, q_len=q_len):
        raise ValueError("fastdeq requires B8 (or B1..8 with FASTDEQ_ALL/F16) q4/q1 G6 D256 and aligned K8/bfp4 pages")
    if min_chunk <= 0 or nsplit <= 0:
        raise ValueError("split count and minimum chunk must be positive")
    batch = seq.shape[0]
    for tensor, size in ((wo, batch * nsplit * 32 * 256), (wml, batch * nsplit * 64)):
        if (tensor.dtype != torch.float32 or tensor.device != q.device
                or not tensor.is_contiguous() or tensor.numel() < size):
            raise ValueError("invalid fastdeq FP32 split workspace")
    sym = "fastdeq_launch_n"
    if f16:
        sym = "fastdeq_f16_q1" if q_len == 1 else "fastdeq_f16_q4"
    with torch.cuda.device(q.device):
        stream = torch.cuda.current_stream(q.device)
        err = _kernel(sym)(
            batch, q.data_ptr(), cache.data_ptr(), bt.data_ptr(), seq.data_ptr(), wo.data_ptr(),
            wml.data_ptr(), q.stride(0), q.stride(1), cache.stride(0), cache.stride(1),
            bt.stride(0), cache.shape[1], qk_scale, nsplit, min_chunk, stream.cuda_stream,
        )
    if err:
        raise RuntimeError(f"fastdeq CUDA launch ({sym}) failed with cudaError_t {err}")
