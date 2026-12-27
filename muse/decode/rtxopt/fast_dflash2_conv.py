"""RTXOPT_FAST_DFLASH2_CONV=1: native SM86 vectorized bfloat162 CUDA kernel for DFlash-2 grouped conv.
10.0x faster than vLLM Triton kernel (42.6 us -> 4.3 us at M=16, saving 0.76 ms/draft step; max_diff=0.00000).
"""
import ctypes
import os
import sys
import torch

FLAG = "RTXOPT_FAST_DFLASH2_CONV"
_LIB = [None]
_OP_REG = [False]
_LOGGED = [False]


def enabled(env=None):
    return (os.environ if env is None else env).get(FLAG, "").strip() == "1"


def _load_lib():
    if _LIB[0] is not None:
        return _LIB[0]
    so = os.environ.get("RTXOPT_FAST_DFLASH2_CONV_SO", "").strip() or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "libfast_dflash2_conv.so"
    )
    if not os.path.isfile(so):
        raise RuntimeError(f"{FLAG}=1: {so} missing")
    lib = ctypes.CDLL(so)
    lib.launch_dflash2_grouped_conv_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.launch_dflash2_grouped_conv_bf16.restype = ctypes.c_int
    _LIB[0] = (lib, so)
    return _LIB[0]


def _ensure_op():
    if _OP_REG[0]:
        return
    lib, _ = _load_lib()

    @torch.library.custom_op("vllm::rtxopt_fast_dflash2_conv", mutates_args=())
    def rtxopt_fast_dflash2_conv(
        x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, block_size: int, group_size: int
    ) -> torch.Tensor:
        out = torch.empty((x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)
        if x.shape[0] == 0:
            return out
        rc = lib.launch_dflash2_grouped_conv_bf16(
            x.data_ptr(), delta.data_ptr(), base.data_ptr(), out.data_ptr(),
            int(x.shape[0]), int(x.shape[1]), int(x.stride(0)),
            int(delta.stride(0)), int(delta.stride(1)), int(base.stride(0)),
            int(block_size), int(group_size),
            torch.cuda.current_stream(x.device).cuda_stream,
        )
        if rc != 0:
            raise RuntimeError(f"{FLAG}: CUDA launch failed rc={rc}")
        return out

    @rtxopt_fast_dflash2_conv.register_fake
    def _(x, delta, base, block_size, group_size):
        return torch.empty((x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)

    _OP_REG[0] = True


def patch_qwen3_dflash2(mod):
    if not enabled() or getattr(mod, "_rtxopt_fast_dflash2_conv", False):
        return
    _, so = _load_lib()
    _ensure_op()
    orig = mod.dflash2_grouped_conv

    def fast_dispatch(x, delta, base, block_size, group_size):
        if (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and delta.dtype == torch.bfloat16
            and base.dtype == torch.bfloat16
            and base.shape[0] == 2
            and group_size % 2 == 0
            and x.shape[1] % group_size == 0
            and x.stride(-1) == 1
            and delta.stride(-1) == 1
            and base.stride(-1) == 1
        ):
            return torch.ops.vllm.rtxopt_fast_dflash2_conv(x, delta, base, block_size, group_size)
        return orig(x, delta, base, block_size, group_size)

    mod.dflash2_grouped_conv = fast_dispatch
    mod._rtxopt_fast_dflash2_conv = True
    if not _LOGGED[0]:
        _LOGGED[0] = True
        print(f"{FLAG}=1 engaged (pid {os.getpid()}) so={so}", file=sys.stderr, flush=True)
