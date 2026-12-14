"""Quantized vocab heads for the RTX decode engine (lever draft-head-quant, PD-SPLIT-DESIGN §9; sitecustomize.py wires it).

RTXOPT_DRAFT_HEAD_Q=int8|int4 (with RTXOPT_DRAFT_VOCAB=N, SPEC_LAR=1): the balanced N-row draft sub-matrix that
`_install_dv` assembles is quantized on device at load and read by a Marlin GEMM instead of a bf16 linear, so a wider
draft vocab costs today's bytes: int8 N=65536 or int4 N=131072 read ~80 MiB/rank, like the bf16 N=32768 head.
  int8: symmetric per row, scalar_types.uint8b128, channelwise scales (group -1).
  int4: symmetric RTN per (row, 128-wide group of the hidden dim), scalar_types.uint4b8.
  "Symmetric" is vLLM's GPTQ convention (quant_utils.quantize_weights without zero points): scale =
  max(|max/qmax|, |min/qmin|) with (qmax, qmin) = (127, -128) or (7, -8); the scale is rounded to bf16 (the Marlin
  scale dtype = the activation dtype) before the weights are rounded against it, so q * s is exactly what Marlin reads.
RTXOPT_LMHEAD_Q8=1 (then RTXOPT_DRAFT_HEAD_Q=shared): the target's lm_head shard is quantized int8 per row the same way
and served through `Int8HeadMethod.apply`, so `LogitsProcessor._apply_head` (target logits and the MTP draft, which
shares the module) runs the Marlin GEMM; the bf16 storage is dropped (the Parameter keeps its shape, dtype and device
as a zero-stride view) to free KV pool. LOSSY for the target distribution: gated as E-share.

The pure-torch half (quantize_rows, dequantize, pack_gptq) runs on CPU (tests/test_draft_head_q_cpu.py); QuantHead
needs CUDA and the installed vLLM's Marlin ops.
"""
import os
import sys
import torch

KINDS = {"int8": (8, -1), "int4": (4, 128)}  # kind -> (bits, group size along the hidden dim; -1 = per row)
_QRANGE = {8: (127, -128), 4: (7, -8)}         # uint8b128 / uint4b8 as signed values
_BIAS = {8: 128, 4: 8}


def quantize_rows(w, bits, group):
    """w [n, K] (rows = vocab ids, K = hidden) -> (q int32 [n, K] signed in [qmin, qmax], s bf16 [n, G]).

    G = 1 for group -1 else K // group. All-zero groups (vocab padding rows) get scale 0 and q 0."""
    qmax, qmin = _QRANGE[bits]
    n, k = w.shape
    g = k if group == -1 else group
    if k % g:
        raise ValueError(f"hidden {k} not divisible by group {g}")
    wf = w.float().reshape(n, k // g, g)
    s = torch.maximum((wf.amax(-1) / qmax).abs(), (wf.amin(-1) / qmin).abs()).to(torch.bfloat16)
    sf = s.float().unsqueeze(-1)
    q = torch.where(sf > 0, torch.round(wf / torch.where(sf > 0, sf, torch.ones_like(sf))), torch.zeros_like(wf))
    return q.clamp_(qmin, qmax).reshape(n, k).to(torch.int32), s


def dequantize(q, s, group):
    """Inverse of quantize_rows, in fp32: q [n, K], s [n, G] -> [n, K]."""
    n, k = q.shape
    g = k if group == -1 else group
    return (q.float().reshape(n, k // g, g) * s.float().unsqueeze(-1)).reshape(n, k)


def pack_gptq(q, bits):
    """Signed q [n, K] -> the GPTQ layout gptq_marlin_repack takes: int32 [K // (32 // bits), n], values biased to
    unsigned, packed along K (= vLLM quant_utils.pack_rows on the [K, n] transpose)."""
    pf = 32 // bits
    n, k = q.shape
    qu = (q.to(torch.int64) + _BIAS[bits]).t().reshape(k // pf, pf, n)
    shifts = (torch.arange(pf, device=q.device, dtype=torch.int64) * bits).view(1, pf, 1)
    packed = (qu << shifts).sum(dim=1)
    return torch.where(packed >= 2 ** 31, packed - 2 ** 32, packed).to(torch.int32)


def check_head(logits_fn, w, bits, group, m=4, rows=512, tol=2e-2):
    """Load-time self-test of a quantized head, run while the bf16 rows `w` [n, K] still exist: logits_fn(x) on m
    seeded random rows vs an fp32 reference (x @ dequantize(quantize_rows(w))^T) at `rows` row ids spread over all n
    output columns, so a wrong repack, scale permutation or kernel config fails the boot instead of silently costing
    acceptance (E1/E2) or target accuracy (E-share). Returns max |got - ref| / max |ref|; raises above `tol` or on NaN.
    The residual should be bf16 dequant/output rounding (2e-3 in the CPU emulation with a bf16 output, tests/; the
    on-device value is the banner's selfcheck=), far below a layout error (~1.5 for rolled rows in the same test)."""
    n, k = w.shape
    gen = torch.Generator(device=w.device).manual_seed(1234)
    x = torch.randn(m, k, generator=gen, device=w.device, dtype=torch.float32).to(w.dtype)
    idx = torch.linspace(0, n - 1, steps=min(rows, n), device=w.device).round().long().unique()
    q, s = quantize_rows(w.index_select(0, idx), bits, group)
    ref = x.float() @ dequantize(q, s, group).t()
    got = logits_fn(x).float()[:, idx]
    scale = ref.abs().max().item()
    rel = (got - ref).abs().max().item() / (scale if scale > 0 else 1.0)
    if not rel <= tol:  # `not <=` also catches NaN
        raise RuntimeError(f"quantized head self-test failed: max rel err {rel:.4g} > {tol} (bits={bits} group={group}"
                           f" n={n} k={k})")
    return rel


def head_bytes(rows, k, kind):
    """Bytes a quantized head of `rows` x `k` holds on one rank (weights + scales); kind 'bf16' for the plain head."""
    if kind == "bf16":
        return rows * k * 2
    bits, group = KINDS[kind]
    groups = 1 if group == -1 else k // group
    return rows * k * bits // 8 + groups * rows * 2


class QuantHead:
    """A [N, K] vocab head held as a Marlin-repacked int8/int4 weight; logits(x) = x @ W^T in the activation dtype.

    N must be a multiple of 64 and K of 128 (Marlin thread tiles); the callers pad N (balanced cut: npad % 64 == 0,
    lm_head shard 62080 = 970 x 64)."""

    def __init__(self, w, kind, chunk=4096):
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.quantization.utils.marlin_utils import MARLIN_MAX_BLOCKS_PER_SM, \
            marlin_make_empty, marlin_make_workspace_new, marlin_permute_scales
        from vllm.scalar_type import scalar_types
        bits, group = KINDS[kind]
        n, k = w.shape
        if n % 64 or k % 128:
            raise ValueError(f"QuantHead {kind}: shape {tuple(w.shape)} is not Marlin-aligned (N % 64, K % 128)")
        self.kind, self.bits, self.group, self.n, self.k, self.dtype = kind, bits, group, n, k, w.dtype
        self.wtype = scalar_types.uint8b128 if bits == 8 else scalar_types.uint4b8
        pf = 32 // bits
        groups = 1 if group == -1 else k // group
        packed = torch.empty(k // pf, n, dtype=torch.int32, device=w.device)
        scales = torch.empty(groups, n, dtype=w.dtype, device=w.device)
        for a in range(0, n, chunk):  # bounded transients: chunk x K fp32, not N x K
            b = min(n, a + chunk)
            q, s = quantize_rows(w[a:b], bits, group)
            packed[:, a:b] = pack_gptq(q, bits)
            scales[:, a:b] = s.t().to(w.dtype)
            del q, s
        self.qweight = ops.gptq_marlin_repack(packed, size_k=k, size_n=n, num_bits=bits)
        del packed
        self.scales = marlin_permute_scales(scales, size_k=k, size_n=n, group_size=group)
        del scales
        self.zp = marlin_make_empty(w.device)
        self.workspace = marlin_make_workspace_new(w.device, MARLIN_MAX_BLOCKS_PER_SM)
        self._f16_op = None
        self._scales_f16 = None
        if bits == 4 and group == 128 and os.environ.get("RTXOPT_MARLIN_F16ACC", "").strip() == "v3":
            import marlin_f16acc
            s16 = self.scales.to(torch.float16)
            if bool(torch.isfinite(s16).all()):
                self._f16_op = marlin_f16acc._load_op()
                self._scales_f16 = s16
                self.scales = s16
        self.nbytes = self.qweight.numel() * self.qweight.element_size() + self.scales.numel() * self.scales.element_size()
        self.selfcheck = check_head(self.logits, w, bits, group)  # fail closed before the caller drops the bf16 rows

    def logits(self, x, bias=None):
        x2 = x.reshape(-1, self.k)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        if self._f16_op is not None:
            if x2.dtype == torch.bfloat16:
                x2 = x2.clamp(-65504.0, 65504.0).to(torch.float16)
            out = self._f16_op(x2, self.qweight, self._scales_f16, self.n, self.k)
        else:
            out = torch.ops.vllm.marlin_gemm(x2, self.qweight, None, self.scales, None, None, self.zp, self.workspace,
                                             self.wtype.id, size_m=x2.shape[0], size_n=self.n, size_k=self.k,
                                             use_atomic_add=False, use_fp32_reduce=True, is_zp_float=False)
        if bias is not None:  # Marlin's own b_bias wants marlin_permute_bias; this head adds it after (none here)
            out = out + bias
        return out.reshape(*x.shape[:-1], self.n)


class Int8HeadMethod:
    """lm_head.quant_method replacement for RTXOPT_LMHEAD_Q8: apply() is the int8 Marlin GEMM over the vocab shard.
    Every other attribute falls through to the original UnquantizedEmbeddingMethod, except the embedding lookup, which
    this head (untied, asserted at install) never serves and which would read the dropped bf16 storage."""

    def __init__(self, head, orig):
        self.head, self.orig = head, orig

    def apply(self, layer, x, bias=None):
        return self.head.logits(x, bias)

    def embedding(self, layer, input_):
        raise RuntimeError("RTXOPT_LMHEAD_Q8: lm_head bf16 storage was dropped; it cannot serve an embedding lookup")

    def __getattr__(self, name):
        if name in ("head", "orig"):  # not yet set (copy/unpickle): no recursion through self.orig
            raise AttributeError(name)
        return getattr(self.orig, name)


_FAST_TOPK_LIB = [None]
_FAST_TOPK_WS = {}
_FAST_TOPK_LOGGED = [False]


def _load_fast_topk(dev):
    if _FAST_TOPK_LIB[0] is not None:
        return _FAST_TOPK_LIB[0]
    import ctypes
    so = os.environ.get("RTXOPT_FAST_DRAFT_TOPK_SO", "").strip() or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "libfast_draft_topk.so"
    )
    if not os.path.isfile(so):
        raise RuntimeError(f"RTXOPT_FAST_DRAFT_TOPK=1: {so} missing")
    lib = ctypes.CDLL(so)
    lib.fast_topk_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.fast_topk_bf16.restype = ctypes.c_int
    # Fail-closed bit-exact self-test on seeded bf16 logits with ties
    g = torch.Generator(device=dev).manual_seed(7771)
    x = torch.randn(4, 16384, dtype=torch.bfloat16, device=dev, generator=g)
    x[:, 100] = 9.5
    x[:, 5000] = 9.5
    rv, _ = x.topk(20, dim=-1)
    cv = torch.empty(4, 32 * 20, dtype=torch.float32, device=dev)
    ci = torch.empty(4, 32 * 20, dtype=torch.int32, device=dev)
    ov = torch.empty(4, 20, dtype=torch.bfloat16, device=dev)
    oi = torch.empty(4, 20, dtype=torch.int64, device=dev)
    rc = lib.fast_topk_bf16(x.data_ptr(), cv.data_ptr(), ci.data_ptr(), ov.data_ptr(), oi.data_ptr(),
                            4, 16384, 16384, 20, 32, torch.cuda.current_stream(dev).cuda_stream)
    torch.cuda.synchronize(dev)
    if rc != 0 or not torch.equal(ov.view(torch.int16), rv.view(torch.int16)) or not torch.equal(
        torch.gather(x, -1, oi).view(torch.int16), rv.view(torch.int16)
    ):
        raise RuntimeError(f"RTXOPT_FAST_DRAFT_TOPK=1: self-test FAILED (rc={rc})")
    _FAST_TOPK_LIB[0] = lib
    if not _FAST_TOPK_LOGGED[0]:
        _FAST_TOPK_LOGGED[0] = True
        print(f"RTXOPT_FAST_DRAFT_TOPK=1 engaged (pid {os.getpid()}) selftest=ok bitexact so={so}",
              file=sys.stderr, flush=True)
    return lib


def make_topk(logits_fn, gid, rows, tp, all_gather):
    """local_topk(hidden, k) for lever D over a balanced head: each rank takes its own top-k (value, global id) pairs,
    one all-gather of [M, tp*k*2], then the global top-k. Returns (values fp32 [M, k], ids int64 [M, k]), values
    descending. logits_fn(hidden) -> [M, npad]; rows past `rows` are padding and masked."""
    use_fast = os.environ.get("RTXOPT_FAST_DRAFT_TOPK", "").strip() == "1"
    if use_fast:
        _load_fast_topk(gid.device)

    def local_topk(hidden_states, k):
        logits = logits_fn(hidden_states)
        if logits.shape[-1] > rows:
            logits[..., rows:] = -float("inf")
        if use_fast and logits.dtype == torch.bfloat16 and logits.dim() == 2 and logits.is_contiguous() and k <= 32:
            b, n = logits.shape
            n_chunks = 32 if n <= 32768 else 64
            if (n + n_chunks - 1) // n_chunks <= 1024 and n_chunks * k <= 2048:
                key = (logits.device.index, n_chunks, k)
                ws = _FAST_TOPK_WS.get(key)
                if ws is None or ws[0].shape[0] < b:
                    cap = max(b, 64)
                    ws = (
                        torch.empty((cap, n_chunks * k), dtype=torch.float32, device=logits.device),
                        torch.empty((cap, n_chunks * k), dtype=torch.int32, device=logits.device),
                    )
                    _FAST_TOPK_WS[key] = ws
                v = torch.empty((b, k), dtype=torch.bfloat16, device=logits.device)
                i = torch.empty((b, k), dtype=torch.int64, device=logits.device)
                lib = _load_fast_topk(logits.device)
                rc = lib.fast_topk_bf16(
                    logits.data_ptr(), ws[0].data_ptr(), ws[1].data_ptr(), v.data_ptr(), i.data_ptr(),
                    b, n, logits.stride(0), k, n_chunks, torch.cuda.current_stream(logits.device).cuda_stream,
                )
                if rc != 0:
                    raise RuntimeError(f"RTXOPT_FAST_DRAFT_TOPK: fast_topk_bf16 failed rc={rc}")
            else:
                v, i = logits.topk(k, dim=-1)
        else:
            v, i = logits.topk(k, dim=-1)
        g = gid[i]
        if tp == 1:
            return v.float(), g
        m = hidden_states.shape[0]
        pair = torch.stack([v.float(), g.float()], dim=-1).reshape(m, k * 2)
        gathered = all_gather(pair, dim=-1).view(m, tp * k, 2)
        gv, gi = gathered[..., 0].topk(k, dim=-1)
        return gv, gathered[..., 1].gather(-1, gi).to(torch.int64)
    return local_topk
