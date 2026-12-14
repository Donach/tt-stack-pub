"""RTXOPT_MARLIN_F16ACC=fl|nf|f32: the int4 Marlin weight GEMMs on GA102's full-rate fp16-accumulate tensor cores.

Why: the RTX 3080 (GA102 GeForce) runs mma.sync with fp32 accumulation at half the fp16-accumulate rate (59.5 vs 119
dense TFLOPS). Stock vLLM Marlin computes bf16 x bf16 -> fp32, so at the MTP verify's M = B*(K+1) = 16..32 rows it is
tensor-bound, not weight-bandwidth-bound (marlinbench 2026-11-01: 268-call sum 7.9 ms at M=4, 11.5 at M=16, 15.6 at
M=32). This lever runs every int4 (uint4b8, group 128) Marlin layer through rtxopt_marlin (marlin_f16acc/, vLLM 0.32's
Marlin rebuilt for sm_86): bf16 activations are read as stored and converted to fp16 in registers (saturating at
+-65504), the weights dequantize to fp16 with fp16 group scales, the MMA accumulates in fp16 for thread_m_blocks <= 2
(M <= 32; fp32 above, i.e. prefill chunks), and the output is written as bf16 from the fp32 reduction.
  fl   fp16 accumulators flushed into fp32 after every 128-wide k tile (one quant group): fp16 error over 128 terms only
  nf   fp16 accumulation over the block's whole k slice (vLLM's own sm_75 semantics)
  f32  same kernel, fp32 accumulation everywhere (control: the input conversion and fp16 dequant alone)
LOSSY (speed over bit-exact): activations and scales round to fp16, partial sums to fp16; gate on GSM8K/retrieval.

Scope: MarlinLinearKernel layers with weight_type uint4b8, group 128, no zero points, 16-bit activations, no bias and
no padding (every int4 linear of ThinkingCap-Qwen3.8-27B AutoRound at TP=4, incl. the MTP layer). The bf16 group
scales are REPLACED by fp16 copies (memory-neutral), so a converted layer always takes the new kernel (all M).
RTXOPT_MARLIN_F16ACC_SKIP=<regex>  layers whose prefix matches (re.search) stay on stock Marlin (e.g. `down_proj`).
RTXOPT_MARLIN_F16ACC_SO=<dir>      build dir with rtxopt_marlin_<v>/rtxopt_marlin_<v>.so (marlin_f16acc/build.py);
  default <this dir>/marlin_f16acc/build.

Fail closed: a missing .so, an unsupported int4 layer that is not skipped, a non-finite fp16 scale, or a load-time
self-test (first converted layer per process: rtxopt vs stock Marlin on seeded activations, rel. Frobenius error must
be < RTXOPT_MARLIN_F16ACC_TOL, default 2e-2) raises inside the worker. The target model must convert >= 1 layer.
Banner per model load per process:
  RTXOPT_MARLIN_F16ACC=<v> engaged (pid N) layers=<converted> skipped=<n> skip=<regex> selftest_relerr=<x>
  scale_relerr_max=<x> scale_min=<x> model=<class> so=<path>
"""
import os
import re
import sys

MODE = os.environ.get("RTXOPT_MARLIN_F16ACC", "").strip()
SKIP = os.environ.get("RTXOPT_MARLIN_F16ACC_SKIP", "").strip()
TOL = float(os.environ.get("RTXOPT_MARLIN_F16ACC_TOL", "2e-2") or "2e-2")
_HERE = os.path.dirname(os.path.abspath(__file__))
SO_DIR = os.environ.get("RTXOPT_MARLIN_F16ACC_SO", "").strip() or os.path.join(_HERE, "marlin_f16acc", "build")
_ERR = None
if MODE not in ("fl", "nf", "v2", "v3", "f32"):
    _ERR = f"RTXOPT_MARLIN_F16ACC={MODE!r}: expected fl, nf, v2, v3 or f32"
try:
    _SKIP_RE = re.compile(SKIP) if SKIP else None
except re.error as e:
    _SKIP_RE, _ERR = None, f"RTXOPT_MARLIN_F16ACC_SKIP={SKIP!r} is not a valid regex: {e}"

LIB = f"rtxopt_marlin_{MODE}"
SO = os.path.join(SO_DIR, LIB, LIB + ".so")
_st = {"conv": 0, "skip": 0, "selftest": None, "relerr": 0.0, "smin": None}
_loads = [0]
_op = [None]


def _load_op():
    if _op[0] is not None:
        return _op[0]
    import torch
    if not os.path.exists(SO):
        raise RuntimeError(f"RTXOPT_MARLIN_F16ACC={MODE}: {SO} not built (marlin_f16acc/build.py)")
    torch.ops.load_library(SO)
    raw = getattr(torch.ops, LIB).gemm
    from vllm.model_executor.layers.quantization.utils.marlin_utils import get_marlin_workspace
    from vllm.utils.torch_utils import direct_register_custom_op

    def _impl(a: torch.Tensor, b_q_weight: torch.Tensor, b_scales: torch.Tensor, size_n: int,
              size_k: int) -> torch.Tensor:
        return raw(a, b_q_weight, b_scales, get_marlin_workspace(a.device), size_n, size_k)

    def _fake(a: torch.Tensor, b_q_weight: torch.Tensor, b_scales: torch.Tensor, size_n: int,
              size_k: int) -> torch.Tensor:
        return torch.empty((a.shape[0], size_n), device=a.device, dtype=torch.bfloat16)

    name = f"{LIB}_gemm"
    if not hasattr(torch.ops.vllm, name):
        direct_register_custom_op(name, _impl, fake_impl=_fake)
    _op[0] = getattr(torch.ops.vllm, name)
    return _op[0]


def _skipped(prefix):
    return bool(_SKIP_RE and prefix and _SKIP_RE.search(prefix))


def _fail(mod):
    raise RuntimeError(_ERR)


def _patch_marlin_kernel(mod):
    import torch
    _BF16, _F16 = torch.bfloat16, torch.float16
    cls = mod.MarlinLinearKernel
    if getattr(cls, "_rtxopt_f16acc", False):
        return
    orig_pwal, orig_apply = cls.process_weights_after_loading, cls.apply_weights

    def process_weights_after_loading(self, layer):
        import torch
        from vllm.scalar_type import scalar_types
        orig_pwal(self, layer)
        c = self.config
        prefix = getattr(layer, "prefix", "") or ""
        if _skipped(prefix):
            _st["skip"] += 1
            return
        k, n = c.partition_weight_shape
        w_q, w_s, _w_zp = self._get_weight_params(layer)
        why = []
        if c.weight_type != scalar_types.uint4b8:
            why.append(f"weight_type={c.weight_type}")
        if c.group_size != 128:
            why.append(f"group_size={c.group_size}")
        if c.zero_points:
            why.append("zero_points")
        if c.act_type is not None and c.act_type.itemsize != 2:
            why.append(f"act_type={c.act_type}")
        if w_s.dtype != torch.bfloat16:
            why.append(f"scales={w_s.dtype}")
        if getattr(layer, "bias", None) is not None:
            why.append("bias")
        if w_q.shape[0] * 16 != k or w_q.shape[1] // 16 * 8 != n or w_s.shape != (k // 128, n):
            why.append(f"padded (w_q {tuple(w_q.shape)}, s {tuple(w_s.shape)}, k={k}, n={n})")
        if why:
            raise RuntimeError(f"RTXOPT_MARLIN_F16ACC={MODE}: {prefix} unsupported ({', '.join(why)}); "
                               "skip it with RTXOPT_MARLIN_F16ACC_SKIP")
        op = _load_op()
        s16 = w_s.data.to(torch.float16)
        if not bool(torch.isfinite(s16).all()):
            raise RuntimeError(f"RTXOPT_MARLIN_F16ACC={MODE}: {prefix} has scales outside fp16 range")
        nz = w_s.data != 0
        rel = ((s16.float() - w_s.data.float()).abs() / w_s.data.float().abs().clamp_min(1e-30))[nz]
        _st["relerr"] = max(_st["relerr"], float(rel.max()) if rel.numel() else 0.0)
        smin = float(w_s.data.float().abs()[nz].min()) if bool(nz.any()) else 0.0
        _st["smin"] = smin if _st["smin"] is None else min(_st["smin"], smin)
        if _st["selftest"] is None:  # first converted layer of this load: rtxopt vs stock on seeded activations
            g = torch.Generator(device=w_q.device).manual_seed(1234)
            errs = []
            for m in ((4, 32, 64) if MODE == "v3" else (4, 32)):
                x = torch.randn(m, k, device=w_q.device, dtype=torch.bfloat16, generator=g)
                ref = orig_apply(self, layer, x).float()
                xin = x.clamp(-65504.0, 65504.0).to(torch.float16) if MODE == "v3" else x
                y = op(xin, w_q, s16, n, k).float()
                errs.append(float((y - ref).norm() / ref.norm().clamp_min(1e-30)))
            err = max(errs)
            if not err < TOL:
                raise RuntimeError(f"RTXOPT_MARLIN_F16ACC={MODE}: self-test on {prefix} rel err {err:.3e} >= {TOL}")
            _st["selftest"] = err
        w_s.data = s16
        layer._rtxopt_f16acc = (n, k)
        _st["conv"] += 1

    def apply_weights(self, layer, x, bias=None):
        nk = getattr(layer, "_rtxopt_f16acc", None)
        if nk is None:
            return orig_apply(self, layer, x, bias)
        n, k = nk
        w_q, w_s, _ = self._get_weight_params(layer)
        x2 = x.reshape(-1, k)
        if MODE == "v3" and x2.dtype == _BF16:
            # Exposed in the torch.compile graph so Inductor fuses clamp+to(fp16) into rms_norm / silu_and_mul.
            x2 = x2.clamp(-65504.0, 65504.0).to(_F16)
        y = _op[0](x2, w_q, w_s, n, k)
        if bias is not None:
            y = y + bias
        return y.reshape(x.shape[:-1] + (n,))

    cls.process_weights_after_loading = process_weights_after_loading
    cls.apply_weights = apply_weights
    cls._rtxopt_f16acc = True


def _patch_base_loader(mod):
    orig = mod.process_weights_after_loading
    if getattr(orig, "_rtxopt_f16acc", False):
        return

    def process_weights_after_loading(model, model_config, target_device):
        orig(model, model_config, target_device)
        st = dict(_st)
        for key in _st:
            _st[key] = None if key in ("selftest", "smin") else (0.0 if key == "relerr" else 0)
        _loads[0] += 1
        if st["conv"] == 0 and _loads[0] == 1:
            raise RuntimeError(f"RTXOPT_MARLIN_F16ACC={MODE}: no int4 Marlin layer of {type(model).__name__} converted")
        if st["conv"] == 0 and st["skip"] == 0:
            return  # a drafter load without int4 layers
        print(f"RTXOPT_MARLIN_F16ACC={MODE} engaged (pid {os.getpid()}) layers={st['conv']} skipped={st['skip']} "
              f"skip={SKIP or 'none'} selftest_relerr={st['selftest'] if st['selftest'] is None else format(st['selftest'], '.3e')} "
              f"scale_relerr_max={st['relerr']:.3e} scale_min={st['smin']} model={type(model).__name__} so={SO}",
              file=sys.stderr, flush=True)

    process_weights_after_loading._rtxopt_f16acc = True
    mod.process_weights_after_loading = process_weights_after_loading


def _patch_compile_cache(mod):
    orig = getattr(mod, "_model_hash_key", None)
    if orig is None or getattr(orig, "_rtxopt_f16acc", False):
        return

    def _model_hash_key(fn):
        import hashlib
        base = orig(fn)
        # Salt the AOT torch.compile cache key so RTXOPT_MARLIN_F16ACC never loads a cached stock
        # marlin_gemm graph (bf16 scales) on fp16-converted scales (which silently corrupts output).
        return hashlib.sha256(f"{base}|rtxopt_marlin_f16acc={MODE}|skip={SKIP}".encode()).hexdigest()

    _model_hash_key._rtxopt_f16acc = True
    mod._model_hash_key = _model_hash_key


def _patch_compilation_config(mod):
    cls = getattr(mod, "CompilationConfig", None)
    orig = getattr(cls, "compute_hash", None) if cls is not None else None
    if orig is None or getattr(orig, "_rtxopt_f16acc", False):
        return

    def compute_hash(self):
        import hashlib
        base = orig(self)
        return hashlib.sha256(f"{base}|rtxopt_marlin_f16acc={MODE}|skip={SKIP}".encode()).hexdigest()

    compute_hash._rtxopt_f16acc = True
    cls.compute_hash = compute_hash


TARGETS = {
    "vllm.model_executor.kernels.linear.mixed_precision.marlin": _patch_marlin_kernel,
    "vllm.model_executor.model_loader.base_loader": _patch_base_loader,
    "vllm.compilation.decorators": _patch_compile_cache,
    "vllm.config.compilation": _patch_compilation_config,
}


def register(patches):
    """Add this lever's post-import patches to a {module: fn} table (see marlin_m32.register)."""
    for name, fn in TARGETS.items():
        fn = _fail if _ERR else fn
        prev = patches.get(name)
        if prev is None:
            patches[name] = fn
        else:
            def chained(mod, _a=prev, _b=fn):
                _a(mod)
                _b(mod)
            patches[name] = chained
