#!/usr/bin/env python3
"""Build the rtxopt_marlin extension variants for lever RTXOPT_MARLIN_F16ACC (sm_86, vLLM 0.32 serving venv).

Run on decode host (no GPU needed), niced:
  source /srv/pd/tools/env.sh; nice -n 10 ~/vllmbench/venv/bin/python build.py [--variants fl,nf,f32] [--out DIR]

Each variant is one .so with its own op namespace (torch.ops.<lib>.gemm), so several can be loaded in one process
(the microbench compares them):
  fl   fp16 accumulation for thread_m_blocks <= 2 (M <= 32), flushed into fp32 after every k tile (128 = one group)
  nf   fp16 accumulation for thread_m_blocks <= 2 over the whole k slice (vLLM's sm_75 semantics), no flush
  f32  bf16-io fp16-compute kernel with fp32 accumulation everywhere (isolates the input-conversion cost)
Every variant reads bf16 activations, writes bf16 output and takes fp16 group-128 scales.
Prints one JSON line per variant: {"variant", "lib", "so"}.
"""
import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = {
    "fl": dict(max_mb=2, flush=1, out_only=0, f16in_only=0),
    "nf": dict(max_mb=2, flush=0, out_only=0, f16in_only=0),
    "v2": dict(max_mb=2, flush=0, out_only=1, f16in_only=0),
    "v3": dict(max_mb=4, flush=0, out_only=0, f16in_only=1),
    "f32": dict(max_mb=0, flush=0, out_only=0, f16in_only=0),
}


def build(variant, out_dir, verbose=False):
    from torch.utils.cpp_extension import load
    cfg = VARIANTS[variant]
    lib = f"rtxopt_marlin_{variant}"
    bdir = os.path.join(out_dir, lib)
    os.makedirs(bdir, exist_ok=True)
    flags = ["-O3", "-std=c++17", "-gencode=arch=compute_86,code=sm_86", "--expt-relaxed-constexpr",
             "-DRTXOPT_F16ACC", "-DRTXOPT_BF16IO", f"-DRTXOPT_F16ACC_MAX_MB={cfg['max_mb']}",
             f"-DRTXOPT_F16ACC_FLUSH={cfg['flush']}", f"-DRTXOPT_LIB={lib}", f"-DMARLIN_NAMESPACE_NAME={lib}_ns",
             "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
             "-U__CUDA_NO_BFLOAT16_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__",
             "-lineinfo"]
    if cfg.get("out_only"):
        flags.append("-DRTXOPT_BF16_OUT_ONLY")
    if cfg.get("f16in_only"):
        flags.append("-DRTXOPT_F16IN_ONLY")
    load(name=lib, sources=[os.path.join(HERE, "csrc", "rtxopt_marlin.cu")],
         extra_include_paths=[os.path.join(HERE, "csrc")], extra_cflags=["-O3", "-std=c++17"],
         extra_cuda_cflags=flags, build_directory=bdir, is_python_module=False, verbose=verbose)
    so = os.path.join(bdir, f"{lib}.so")
    if not os.path.exists(so):
        raise SystemExit(f"build of {lib} produced no {so}")
    return {"variant": variant, "lib": lib, "so": so, **cfg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="fl,nf,f32")
    ap.add_argument("--out", default=os.path.join(HERE, "build"))
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")
    os.environ.setdefault("MAX_JOBS", "4")
    if a.clean and os.path.isdir(a.out):
        shutil.rmtree(a.out)
    for v in a.variants.split(","):
        print(json.dumps(build(v, a.out, a.verbose)), flush=True)


if __name__ == "__main__":
    sys.exit(main())
