# rtxopt_a8x: W4A16 GEMM on the W4A8 Marlin weight layout (lever `RTXOPT_MARLIN_M32=a8x`)

There is one int4 weight buffer per layer, in vLLM's `is_a_8bit` Marlin layout with the zero-point fold:

- At M >= 32 it is read by vLLM's int8 Marlin (`a=kS8 x b=kU4` with zero points).
- At M < 32 it is read by this kernel: a bf16 MMA whose B values are bit-identical to stock W4A16 Marlin.

The Python side is `../marlin_a8x.py`, reached through `marlin_m32.py` with mode `a8x`. sitecustomize already imports marlin_m32 for any `RTXOPT_MARLIN_M32` value, so no new registration is needed.

## Build (dev host or nixos, never a card host)

```
tools/pd-split/rtx/rtxopt/marlin_a8x/build.sh <out_dir>      # CUDA 13.0 from nixpkgs (Attic), sm_86 + compute_80 PTX
```

The output is `<out_dir>/librtxopt_a8x.so`:

- It has a plain C ABI and no torch headers.
- Its only NEEDED CUDA library is `libcudart.so.13`. The serving venv's torch 2.13+cu130 has already loaded that runtime when the lever opens the .so.
- `ptxas.log` sits next to it. All 4 instantiations have 0 spills and use 64-111 registers.

To install, copy the .so next to the lever (default path `<rtxopt>/marlin_a8x/build/librtxopt_a8x.so`, or set `RTXOPT_MARLIN_A8X_SO`):

```
ssh operator@decode-host mkdir -p /srv/pd/pd-split/rtxopt/marlin_a8x/build
scp <out_dir>/librtxopt_a8x.so operator@decode-host:/srv/pd/pd-split/rtxopt/marlin_a8x/build/
```

## Kernel (csrc/rtxopt_a8x.cu), v2 (ABI 2)

v1 failed the w7 gate on gate_up (a8x/stock 1.06/1.10/1.32 at M 1/4/16). Every v1 warp re-read A through L2, with no async pipeline. v2 follows stock Marlin's small-batch structure on sm_86:

- **Thread block:** thread_k 128 x thread_n 128 with 256 threads. Stock's `{128, 64, 128}` is used when N/128*4 <= #SMs.
- **Pipeline:** 4-stage `cp.async.cg` pipeline (wait_group 2, one `__syncthreads` per stage) carrying the B tiles, the A rows and the stage's group scales through shared memory. One stage is 128 k, which is one quant group.
- **Warps:** TN n-tiles x 2 k-halves. The k-halves are summed in smem in a fixed order.
- **Dequant:** nibble pairs (i, i+4) go through `0x43004300` to bf16 pairs of real k (4t, 4t+2), (4t+16, 4t+18), (4t+1, 4t+3) and (4t+17, 4t+19).
- **A operand:** read from smem in the same permuted k order, as 8-byte reads per thread, then `__byte_perm` 0x5410 / 0x7632. A rows are padded to 288 B so the reads are conflict-free.
- **Scales:** the signed bf16 copy `s16[K/128][N]`. The sign selects the zero point (7 if s < 0, else 8) and the multiplier is |s|.
- **B values:** bit-identical to stock W4A16 Marlin.
- **Split-K:** grid = n blocks x splits, with whole stages per split. fp32 partials are reduced by the last block to arrive, in a fixed order, so results are deterministic.
- **Instantiations:** (MB, thread_n) in {1, 2} x {64, 128}. Smem per block is 35-71 KB, using the dynamic-smem opt-in. 0 spills, 64-111 registers.
- **gate_up (N=8704):** 68 blocks of 128 columns, full K each, so splits = 1. That is the same partition stock Marlin's persistent striping gives on 68 SMs.

## Tests

| Test | Where | What |
|---|---|---|
| `tests/test_marlin_a8x_cpu.py` | CPU (decode host, cores 64-95, nice 19) | lane-exact emulation of the kernel's index math on real zp-folded, a8-repacked shards |
| `tests/test_marlin_a8x_hooks.py` | CPU | marlin_m32 -> marlin_a8x wiring, fail-closed configs, a8 refuses signed scales, real-vLLM patch check |
| `tests/test_marlin_a8x_gpu.py` | GPU window | real repack == reference; every M 1..32 x cfg x splits vs stock W4A16 Marlin; the custom op on both sides of MIN_M; CUDA graph == eager |
| `../../a8x_gateup_bench.py` | GPU window | the gate: gate_up only, interleaved rounds, medians; M>=32 decomposition (quant / int8 kernel / outlier split) |
| `../../w4a8_gpu_check.py --served --gate` | GPU window | all served shapes (informational since the arm is gate_up-only) |

## Env

See `../marlin_a8x.py`. The main settings:

- `RTXOPT_MARLIN_A8_MIN_M` (32).
- `RTXOPT_MARLIN_A8_SKIP`.
- `RTXOPT_MARLIN_A8X_CFG` (0 = stock's thread_n rule; or 64 / 128).
- `RTXOPT_MARLIN_A8X_SPLITS` (0 = round(#SMs / n blocks)).
- `RTXOPT_MARLIN_A8X_OUTLIERS` with `RTXOPT_MARLIN_A8X_CALIB`. The calibration file comes from `w4a8_screen.py forward --calib-out`.
