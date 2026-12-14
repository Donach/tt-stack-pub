#ifndef FLASHINFER_COMM_PCIE_IPC_ALL_REDUCE_RTX_BW80_CUH_
#define FLASHINFER_COMM_PCIE_IPC_ALL_REDUCE_RTX_BW80_CUH_

#include <cuda_fp8.h>
#include "pcie_ipc_all_reduce_rtx_q8.cuh"

namespace flashinfer {
namespace comm {
namespace pcie_ipc_rtx {

// New bw80 variants (14..21), append-only after kVariantCountQ8 = 14:
//   14: kPaceQ8PackRel    - symmetric 2-shot, contiguous packed INT8-g64 (33 u4/warp = 0.516x), Release=true, Lead=0
//   15: kPaceQ8PackL4     - symmetric 2-shot, contiguous packed INT8-g64, Release=false, Lead=4
//   16: kPaceQ8PackL0     - symmetric 2-shot, contiguous packed INT8-g64, Release=false, Lead=0
//   17: kPaceFP8Rel       - symmetric 2-shot, zero-scale FP8 E5M2 (32 u4/warp = 0.500x), Release=true
//   18: kPaceLeaf0BF16Rel - asymmetric frac0=0 (3x3 Latin square), exact lossless BF16 (fp32 sum), Release=true
//   19: kPaceLeaf0BF16Lax - asymmetric frac0=0 (3x3 Latin square), exact lossless BF16 (fp32 sum), Release=false
//   20: kPaceLeaf0Q8Rel   - asymmetric frac0=0 + contiguous packed INT8-g64 (2.9x less on GPU0 x8!), Release=true
//   21: kPaceLeaf0Q8Lax   - asymmetric frac0=0 + contiguous packed INT8-g64, Release=false
constexpr int kVariantPaceQ8PackRel = 14;
constexpr int kVariantPaceQ8PackL4 = 15;
constexpr int kVariantPaceQ8PackL0 = 16;
constexpr int kVariantPaceFP8Rel = 17;
constexpr int kVariantPaceLeaf0BF16Rel = 18;
constexpr int kVariantPaceLeaf0BF16Lax = 19;
constexpr int kVariantPaceLeaf0Q8Rel = 20;
constexpr int kVariantPaceLeaf0Q8Lax = 21;
constexpr int kVariantStagedQ8Pack = 22;
constexpr int kVariantOneShotQ8Pack = 23;
constexpr int kVariantCountBw80 = 24;

__host__ __device__ constexpr bool is_bw80_variant(int v) {
  return v >= kVariantPaceQ8PackRel && v < kVariantCountBw80;
}

__device__ __forceinline__ uint32_t q8p_enc1(float x, float inv_s) {
  int q = __float2int_rn(x * inv_s);
  q = max(-127, min(127, q));
  return static_cast<uint32_t>(q + 128);
}

__device__ __forceinline__ uint4 q8p_encode16(const float (&v)[16], float inv_s) {
  uint32_t w[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    w[k] = q8p_enc1(v[4 * k], inv_s) | (q8p_enc1(v[4 * k + 1], inv_s) << 8) |
           (q8p_enc1(v[4 * k + 2], inv_s) << 16) | (q8p_enc1(v[4 * k + 3], inv_s) << 24);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ void q8p_decode16(uint4 d, float s, float (&v)[16]) {
  const uint32_t w[4] = {d.x, d.y, d.z, d.w};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t x = w[k];
    v[4 * k + 0] = static_cast<float>(static_cast<int>(x & 0xffu) - 128) * s;
    v[4 * k + 1] = static_cast<float>(static_cast<int>((x >> 8) & 0xffu) - 128) * s;
    v[4 * k + 2] = static_cast<float>(static_cast<int>((x >> 16) & 0xffu) - 128) * s;
    v[4 * k + 3] = static_cast<float>(static_cast<int>((x >> 24) & 0xffu) - 128) * s;
  }
}

__device__ __forceinline__ void q8p_quant_warp(const float (&v)[16], int lane, uint4& data_u4, uint4& sc_pack,
                                               float& my_s) {
  const int lg = lane >> 2;
  const unsigned gmask = 0xfu << (lg * 4);
  float m = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) m = q8_nmax(m, fabsf(v[i]));
  m = q8_nmax(m, __shfl_xor_sync(gmask, m, 1, 4));
  m = q8_nmax(m, __shfl_xor_sync(gmask, m, 2, 4));
  __nv_bfloat16 bs = __float2bfloat16_rn(m * (1.0f / 127.0f));
  float s = __bfloat162float(bs);
  uint32_t sbits = static_cast<uint32_t>(__bfloat16_as_ushort(bs));
  if (s == 0.0f) {
    sbits = 0x8000u;
  }
  my_s = s;
  const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
  data_u4 = q8p_encode16(v, inv_s);
  uint32_t s0 = __shfl_sync(0xffffffffu, sbits, 0);
  uint32_t s1 = __shfl_sync(0xffffffffu, sbits, 4);
  uint32_t s2 = __shfl_sync(0xffffffffu, sbits, 8);
  uint32_t s3 = __shfl_sync(0xffffffffu, sbits, 12);
  uint32_t s4 = __shfl_sync(0xffffffffu, sbits, 16);
  uint32_t s5 = __shfl_sync(0xffffffffu, sbits, 20);
  uint32_t s6 = __shfl_sync(0xffffffffu, sbits, 24);
  uint32_t s7 = __shfl_sync(0xffffffffu, sbits, 28);
  sc_pack = make_uint4(s0 | (s1 << 16), s2 | (s3 << 16), s4 | (s5 << 16), s6 | (s7 << 16));
}

__device__ __forceinline__ float q8p_extract_scale(uint4 sp, int lg) {
  uint32_t spx = __shfl_sync(0xffffffffu, sp.x, 0);
  uint32_t spy = __shfl_sync(0xffffffffu, sp.y, 0);
  uint32_t spz = __shfl_sync(0xffffffffu, sp.z, 0);
  uint32_t spw = __shfl_sync(0xffffffffu, sp.w, 0);
  uint32_t pair = (lg < 2) ? spx : ((lg < 4) ? spy : ((lg < 6) ? spz : spw));
  uint16_t bits = static_cast<uint16_t>((lg & 1) ? (pair >> 16) : (pair & 0xffffu));
  return q8_scale_from_bits(bits);
}

__device__ __forceinline__ uint32_t fp8_nonzero_u32(uint32_t w) {
  uint32_t z0 = ((w & 0x000000ffu) == 0u) ? 0x00000080u : 0u;
  uint32_t z1 = ((w & 0x0000ff00u) == 0u) ? 0x00008000u : 0u;
  uint32_t z2 = ((w & 0x00ff0000u) == 0u) ? 0x00800000u : 0u;
  uint32_t z3 = ((w & 0xff000000u) == 0u) ? 0x80000000u : 0u;
  return w | z0 | z1 | z2 | z3;
}

__device__ __forceinline__ uint4 fp8_e5m2_encode16(const float (&v)[16]) {
  uint32_t w[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v[4 * k], v[4 * k + 1]), __NV_SATFINITE, __NV_E5M2);
    __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v[4 * k + 2], v[4 * k + 3]), __NV_SATFINITE, __NV_E5M2);
    w[k] = fp8_nonzero_u32(static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16));
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ void fp8_e5m2_decode16(uint4 d, float (&v)[16]) {
  const uint32_t w[4] = {d.x, d.y, d.z, d.w};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w[k] & 0xffffu), __NV_E5M2);
    __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w[k] >> 16), __NV_E5M2);
    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    v[4 * k + 0] = f0.x;
    v[4 * k + 1] = f0.y;
    v[4 * k + 2] = f1.x;
    v[4 * k + 3] = f1.y;
  }
}

template <typename T, bool Release, int Lead, bool UseFP8>
__global__ __launch_bounds__(1024, 1) void ipc_rsag_pace_q8pack_kernel(
    const PushOneshotParamData<T> __grid_constant__ params) {
  constexpr int WorldSize = 4;
  constexpr int kWarpStrideU4 = UseFP8 ? 32 : 33;

  int32_t* self_signal = reinterpret_cast<int32_t*>(params.signal_ptrs[params.rank]);
  int flag = static_cast<int32_t>(
      static_cast<uint32_t>(load_acquire_i32(self_signal + flag_offset(blockIdx.x, params.max_blocks, WorldSize))) +
      1u);
  int32_t* epoch_slot = params.epoch_slots + blockIdx.x;
  int epoch = advance_scratch_epoch(params.scratch_state, epoch_slot);
  const int stage_offset = epoch * params.epoch_stride_packs;

  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int num_warps_grid = (gridDim.x * blockDim.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int lg = lane >> 2;

  const int total_warps = params.num_packs / 64;
  const int part_w = total_warps / WorldSize;
  const int rank = params.rank;
  const int my_w0 = rank * part_w;
  const int my_w1 = (rank == WorldSize - 1) ? total_warps : my_w0 + part_w;

  uint4 const* input = reinterpret_cast<uint4 const*>(params.input);
  uint4* output = reinterpret_cast<uint4*>(params.output);
  uint4* local_buffer = reinterpret_cast<uint4*>(params.tmp_ptrs[rank]);
  uint4* my_slot = local_buffer + stage_offset + rank * params.rank_stride_packs;
  const uint4 zero = {0u, 0u, 0u, 0u};

  pace_wait<Release>(self_signal, pace_pred(rank, 5), params.max_blocks, kRingRsPhase0 + 5,
                     static_cast<int32_t>(static_cast<uint32_t>(flag) - 1u));

#pragma unroll
  for (int p = 0; p < WorldSize - 1; ++p) {
    if (p > 0) {
      pace_wait<Release>(self_signal, pace_pred(rank, p - 1), params.max_blocks, kRingRsPhase0 + p - 1, flag);
    }
    const int target = (rank + 1 + p) % WorldSize;
    const int tw0 = target * part_w;
    const int tw1 = (target == WorldSize - 1) ? total_warps : tw0 + part_w;
    const int tw_mid = tw1 - ((tw1 - tw0) * Lead) / 8;
    uint4* tslot = reinterpret_cast<uint4*>(params.tmp_ptrs[target]) + stage_offset + rank * params.rank_stride_packs;

    auto send_warp = [&](int w) {
      float v[16];
      q8_unpack2<T>(input[64 * w + 2 * lane], input[64 * w + 2 * lane + 1], v);
      if constexpr (UseFP8) {
        store_u4_volatile(tslot, 32 * w + lane, fp8_e5m2_encode16(v));
      } else {
        uint4 d, sc;
        float my_s;
        q8p_quant_warp(v, lane, d, sc, my_s);
        store_u4_volatile(tslot, 33 * w + lane, d);
        if (lane == 0) store_u4_volatile(tslot, 33 * w + 32, sc);
      }
    };

    int w = tw0 + warp_id;
    for (; w < tw_mid; w += num_warps_grid) send_warp(w);
    pace_signal<Release>(params.signal_ptrs, rank, pace_dep(rank, p), params.max_blocks, kRingRsPhase0 + p, flag);
    for (; w < tw1; w += num_warps_grid) send_warp(w);
  }

  for (int w = my_w0 + warp_id; w < my_w1; w += num_warps_grid) {
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
#pragma unroll
    for (int peer = 0; peer < WorldSize; ++peer) {
      float v[16];
      if (peer == rank) {
        q8_unpack2<T>(input[64 * w + 2 * lane], input[64 * w + 2 * lane + 1], v);
      } else {
        uint4* pslot = local_buffer + stage_offset + peer * params.rank_stride_packs;
        uint4 d;
        do {
          d = load_u4_volatile(pslot, kWarpStrideU4 * w + lane);
        } while (q8_has_zero_byte_u4(d));
        if constexpr (UseFP8) {
          fp8_e5m2_decode16(d, v);
          store_u4_volatile(pslot, 32 * w + lane, zero);
        } else {
          uint4 sp = zero;
          if (lane == 0) {
            do {
              sp = load_u4_volatile(pslot, 33 * w + 32);
            } while (has_pos_zero_u4_16(sp));
          }
          float s = q8p_extract_scale(sp, lg);
          q8p_decode16(d, s, v);
          store_u4_volatile(pslot, 33 * w + lane, zero);
          if (lane == 0) store_u4_volatile(pslot, 33 * w + 32, zero);
        }
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) acc[i] += v[i];
    }
    float o[16];
    if constexpr (UseFP8) {
      uint4 d = fp8_e5m2_encode16(acc);
      store_u4_volatile(my_slot, 32 * w + lane, d);
      fp8_e5m2_decode16(d, o);
    } else {
      uint4 d, sc;
      float my_s;
      q8p_quant_warp(acc, lane, d, sc, my_s);
      store_u4_volatile(my_slot, 33 * w + lane, d);
      if (lane == 0) store_u4_volatile(my_slot, 33 * w + 32, sc);
      q8p_decode16(d, my_s, o);
    }
    uint4 oa, ob;
    q8_pack2<T>(o, oa, ob);
    output[64 * w + 2 * lane] = oa;
    output[64 * w + 2 * lane + 1] = ob;
  }

#pragma unroll
  for (int p = 0; p < WorldSize - 1; ++p) {
    const int q = WorldSize - 1 + p;
    pace_wait<Release>(self_signal, pace_pred(rank, q - 1), params.max_blocks, kRingRsPhase0 + q - 1, flag);
    const int target = (rank + 1 + p) % WorldSize;
    const int mw_mid = my_w1 - ((my_w1 - my_w0) * Lead) / 8;
    uint4* tslot = reinterpret_cast<uint4*>(params.tmp_ptrs[target]) + stage_offset + rank * params.rank_stride_packs;

    auto fwd_warp = [&](int w) {
      store_u4_volatile(tslot, kWarpStrideU4 * w + lane, load_u4_volatile(my_slot, kWarpStrideU4 * w + lane));
      if constexpr (!UseFP8) {
        if (lane == 0) store_u4_volatile(tslot, 33 * w + 32, load_u4_volatile(my_slot, 33 * w + 32));
      }
    };

    int w = my_w0 + warp_id;
    for (; w < mw_mid; w += num_warps_grid) fwd_warp(w);
    pace_signal<Release>(params.signal_ptrs, rank, pace_dep(rank, q), params.max_blocks, kRingRsPhase0 + q, flag);
    for (; w < my_w1; w += num_warps_grid) fwd_warp(w);
  }

  for (int w = warp_id; w < total_warps; w += num_warps_grid) {
    int owner = (part_w > 0) ? (w / part_w) : 3;
    if (owner > 3) owner = 3;
    if (owner == rank) continue;
    uint4* oslot = local_buffer + stage_offset + owner * params.rank_stride_packs;
    uint4 d;
    do {
      d = load_u4_volatile(oslot, kWarpStrideU4 * w + lane);
    } while (q8_has_zero_byte_u4(d));
    float o[16];
    if constexpr (UseFP8) {
      fp8_e5m2_decode16(d, o);
      store_u4_volatile(oslot, 32 * w + lane, zero);
    } else {
      uint4 sp = zero;
      if (lane == 0) {
        do {
          sp = load_u4_volatile(oslot, 33 * w + 32);
        } while (has_pos_zero_u4_16(sp));
      }
      float s = q8p_extract_scale(sp, lg);
      q8p_decode16(d, s, o);
      store_u4_volatile(oslot, 33 * w + lane, zero);
      if (lane == 0) store_u4_volatile(oslot, 33 * w + 32, zero);
    }
    uint4 oa, ob;
    q8_pack2<T>(o, oa, ob);
    output[64 * w + 2 * lane] = oa;
    output[64 * w + 2 * lane + 1] = ob;
  }
  for (int w = my_w0 + warp_id; w < my_w1; w += num_warps_grid) {
    store_u4_volatile(my_slot, kWarpStrideU4 * w + lane, zero);
    if constexpr (!UseFP8) {
      if (lane == 0) store_u4_volatile(my_slot, 33 * w + 32, zero);
    }
  }

  if (threadIdx.x == 0) {
    if constexpr (Release) {
      store_release_i32(self_signal + flag_offset(blockIdx.x, params.max_blocks, WorldSize), flag);
    } else {
      store_volatile_i32(self_signal + flag_offset(blockIdx.x, params.max_blocks, WorldSize), flag);
    }
  }
  debug_commit_per_block_epoch(epoch_slot, epoch);
}

__device__ __forceinline__ int leaf0_wbeg(int owner, int W) {
  if (owner == 1) return 0;
  if (owner == 2) return (W + 2) / 3;
  if (owner == 3) return (2 * W + 2) / 3;
  return 0;
}
__device__ __forceinline__ int leaf0_wend(int owner, int W) {
  if (owner == 1) return (W + 2) / 3;
  if (owner == 2) return (2 * W + 2) / 3;
  if (owner == 3) return W;
  return 0;
}
__device__ __forceinline__ int leaf0_owner_of(int w, int W) {
  int e1 = (W + 2) / 3;
  int e2 = (2 * W + 2) / 3;
  return (w < e1) ? 1 : ((w < e2) ? 2 : 3);
}

template <typename T, bool UseQ8, bool Release>
__global__ __launch_bounds__(1024, 1) void ipc_rsag_pace_leaf0_kernel(
    const PushOneshotParamData<T> __grid_constant__ params) {
  constexpr int WorldSize = 4;
  int32_t* self_signal = reinterpret_cast<int32_t*>(params.signal_ptrs[params.rank]);
  int flag = static_cast<int32_t>(
      static_cast<uint32_t>(load_acquire_i32(self_signal + flag_offset(blockIdx.x, params.max_blocks, WorldSize))) +
      1u);
  int32_t* epoch_slot = params.epoch_slots + blockIdx.x;
  int epoch = advance_scratch_epoch(params.scratch_state, epoch_slot);
  const int stage_offset = epoch * params.epoch_stride_packs;

  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int num_warps_grid = (gridDim.x * blockDim.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int lg = lane >> 2;
  const int rank = params.rank;
  const int W = params.num_packs / 64;
  const int my_w0 = leaf0_wbeg(rank, W);
  const int my_w1 = leaf0_wend(rank, W);

  uint4 const* input = reinterpret_cast<uint4 const*>(params.input);
  uint4* output = reinterpret_cast<uint4*>(params.output);
  uint4* local_buffer = reinterpret_cast<uint4*>(params.tmp_ptrs[rank]);
  uint4* my_slot = local_buffer + stage_offset + rank * params.rank_stride_packs;
  const uint4 zero = {0u, 0u, 0u, 0u};

  auto rs_push = [&](int target) {
    const int tw0 = leaf0_wbeg(target, W);
    const int tw1 = leaf0_wend(target, W);
    uint4* tslot = reinterpret_cast<uint4*>(params.tmp_ptrs[target]) + stage_offset + rank * params.rank_stride_packs;
    for (int w = tw0 + warp_id; w < tw1; w += num_warps_grid) {
      uint4 a = input[64 * w + 2 * lane], b = input[64 * w + 2 * lane + 1];
      if constexpr (UseQ8) {
        float v[16];
        q8_unpack2<T>(a, b, v);
        uint4 d, sc;
        float my_s;
        q8p_quant_warp(v, lane, d, sc, my_s);
        store_u4_volatile(tslot, 33 * w + lane, d);
        if (lane == 0) store_u4_volatile(tslot, 33 * w + 32, sc);
      } else {
        store_u4_volatile(tslot, 64 * w + 2 * lane, clear_pos_zero_u4_16(a));
        store_u4_volatile(tslot, 64 * w + 2 * lane + 1, clear_pos_zero_u4_16(b));
      }
    }
  };

  auto ag_push = [&](int target) {
    uint4* tslot = reinterpret_cast<uint4*>(params.tmp_ptrs[target]) + stage_offset + rank * params.rank_stride_packs;
    for (int w = my_w0 + warp_id; w < my_w1; w += num_warps_grid) {
      if constexpr (UseQ8) {
        store_u4_volatile(tslot, 33 * w + lane, load_u4_volatile(my_slot, 33 * w + lane));
        if (lane == 0) store_u4_volatile(tslot, 33 * w + 32, load_u4_volatile(my_slot, 33 * w + 32));
      } else {
        store_u4_volatile(tslot, 64 * w + 2 * lane, load_u4_volatile(my_slot, 64 * w + 2 * lane));
        store_u4_volatile(tslot, 64 * w + 2 * lane + 1, load_u4_volatile(my_slot, 64 * w + 2 * lane + 1));
      }
    }
  };

  if (rank == 0) { rs_push(1); pace_signal<Release>(params.signal_ptrs, 0, 3, params.max_blocks, kRingRsPhase0 + 0, flag); }
  else if (rank == 1) { rs_push(2); pace_signal<Release>(params.signal_ptrs, 1, 0, params.max_blocks, kRingRsPhase0 + 0, flag); }
  else if (rank == 2) { rs_push(3); pace_signal<Release>(params.signal_ptrs, 2, 1, params.max_blocks, kRingRsPhase0 + 0, flag); }

  if (rank == 0) { pace_wait<Release>(self_signal, 1, params.max_blocks, kRingRsPhase0 + 0, flag); rs_push(2); pace_signal<Release>(params.signal_ptrs, 0, 3, params.max_blocks, kRingRsPhase0 + 1, flag); }
  else if (rank == 1) { pace_wait<Release>(self_signal, 2, params.max_blocks, kRingRsPhase0 + 0, flag); rs_push(3); pace_signal<Release>(params.signal_ptrs, 1, 0, params.max_blocks, kRingRsPhase0 + 1, flag); }
  else if (rank == 3) { pace_wait<Release>(self_signal, 0, params.max_blocks, kRingRsPhase0 + 0, flag); rs_push(1); pace_signal<Release>(params.signal_ptrs, 3, 2, params.max_blocks, kRingRsPhase0 + 1, flag); }

  if (rank == 0) { pace_wait<Release>(self_signal, 1, params.max_blocks, kRingRsPhase0 + 1, flag); rs_push(3); pace_signal<Release>(params.signal_ptrs, 0, 1, params.max_blocks, kRingRsPhase0 + 2, flag); }
  else if (rank == 2) { pace_wait<Release>(self_signal, 3, params.max_blocks, kRingRsPhase0 + 1, flag); rs_push(1); }
  else if (rank == 3) { pace_wait<Release>(self_signal, 0, params.max_blocks, kRingRsPhase0 + 1, flag); rs_push(2); }

  if (rank > 0) {
    for (int w = my_w0 + warp_id; w < my_w1; w += num_warps_grid) {
      float acc[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
#pragma unroll
      for (int peer = 0; peer < WorldSize; ++peer) {
        float v[16];
        if (peer == rank) {
          q8_unpack2<T>(input[64 * w + 2 * lane], input[64 * w + 2 * lane + 1], v);
        } else {
          uint4* pslot = local_buffer + stage_offset + peer * params.rank_stride_packs;
          if constexpr (UseQ8) {
            uint4 d;
            do { d = load_u4_volatile(pslot, 33 * w + lane); } while (q8_has_zero_byte_u4(d));
            uint4 sp = zero;
            if (lane == 0) {
              do { sp = load_u4_volatile(pslot, 33 * w + 32); } while (has_pos_zero_u4_16(sp));
            }
            float s = q8p_extract_scale(sp, lg);
            q8p_decode16(d, s, v);
            store_u4_volatile(pslot, 33 * w + lane, zero);
            if (lane == 0) store_u4_volatile(pslot, 33 * w + 32, zero);
          } else {
            uint4 a, b;
            do { a = load_u4_volatile(pslot, 64 * w + 2 * lane); } while (has_pos_zero_u4_16(a));
            do { b = load_u4_volatile(pslot, 64 * w + 2 * lane + 1); } while (has_pos_zero_u4_16(b));
            q8_unpack2<T>(a, b, v);
            store_u4_volatile(pslot, 64 * w + 2 * lane, zero);
            store_u4_volatile(pslot, 64 * w + 2 * lane + 1, zero);
          }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] += v[i];
      }
      if constexpr (UseQ8) {
        uint4 d, sc;
        float my_s;
        q8p_quant_warp(acc, lane, d, sc, my_s);
        store_u4_volatile(my_slot, 33 * w + lane, d);
        if (lane == 0) store_u4_volatile(my_slot, 33 * w + 32, sc);
        float o[16];
        q8p_decode16(d, my_s, o);
        uint4 oa, ob;
        q8_pack2<T>(o, oa, ob);
        output[64 * w + 2 * lane] = oa;
        output[64 * w + 2 * lane + 1] = ob;
      } else {
        uint4 oa, ob;
        q8_pack2<T>(acc, oa, ob);
        output[64 * w + 2 * lane] = oa;
        output[64 * w + 2 * lane + 1] = ob;
        store_u4_volatile(my_slot, 64 * w + 2 * lane, clear_pos_zero_u4_16(oa));
        store_u4_volatile(my_slot, 64 * w + 2 * lane + 1, clear_pos_zero_u4_16(ob));
      }
    }
  }

  if (rank == 1) { ag_push(0); pace_signal<Release>(params.signal_ptrs, 1, 2, params.max_blocks, kRingRsPhase0 + 3, flag); }
  else if (rank == 2) { ag_push(1); pace_signal<Release>(params.signal_ptrs, 2, 3, params.max_blocks, kRingRsPhase0 + 3, flag); }
  else if (rank == 3) { ag_push(2); pace_signal<Release>(params.signal_ptrs, 3, 1, params.max_blocks, kRingRsPhase0 + 3, flag); }

  if (rank == 1) { pace_wait<Release>(self_signal, 0, params.max_blocks, kRingRsPhase0 + 2, flag); ag_push(3); pace_signal<Release>(params.signal_ptrs, 1, 2, params.max_blocks, kRingRsPhase0 + 4, flag); }
  else if (rank == 2) { pace_wait<Release>(self_signal, 1, params.max_blocks, kRingRsPhase0 + 3, flag); ag_push(0); pace_signal<Release>(params.signal_ptrs, 2, 3, params.max_blocks, kRingRsPhase0 + 4, flag); }
  else if (rank == 3) { pace_wait<Release>(self_signal, 2, params.max_blocks, kRingRsPhase0 + 3, flag); ag_push(1); }

  if (rank == 1) { pace_wait<Release>(self_signal, 3, params.max_blocks, kRingRsPhase0 + 3, flag); ag_push(2); }
  else if (rank == 2) { pace_wait<Release>(self_signal, 1, params.max_blocks, kRingRsPhase0 + 4, flag); ag_push(3); }
  else if (rank == 3) { pace_wait<Release>(self_signal, 2, params.max_blocks, kRingRsPhase0 + 4, flag); ag_push(0); }

  for (int w = warp_id; w < W; w += num_warps_grid) {
    int owner = leaf0_owner_of(w, W);
    if (owner == rank) continue;
    uint4* oslot = local_buffer + stage_offset + owner * params.rank_stride_packs;
    if constexpr (UseQ8) {
      uint4 d;
      do { d = load_u4_volatile(oslot, 33 * w + lane); } while (q8_has_zero_byte_u4(d));
      uint4 sp = zero;
      if (lane == 0) {
        do { sp = load_u4_volatile(oslot, 33 * w + 32); } while (has_pos_zero_u4_16(sp));
      }
      float s = q8p_extract_scale(sp, lg);
      float o[16];
      q8p_decode16(d, s, o);
      uint4 oa, ob;
      q8_pack2<T>(o, oa, ob);
      output[64 * w + 2 * lane] = oa;
      output[64 * w + 2 * lane + 1] = ob;
      store_u4_volatile(oslot, 33 * w + lane, zero);
      if (lane == 0) store_u4_volatile(oslot, 33 * w + 32, zero);
    } else {
      uint4 a, b;
      do { a = load_u4_volatile(oslot, 64 * w + 2 * lane); } while (has_pos_zero_u4_16(a));
      do { b = load_u4_volatile(oslot, 64 * w + 2 * lane + 1); } while (has_pos_zero_u4_16(b));
      output[64 * w + 2 * lane] = a;
      output[64 * w + 2 * lane + 1] = b;
      store_u4_volatile(oslot, 64 * w + 2 * lane, zero);
      store_u4_volatile(oslot, 64 * w + 2 * lane + 1, zero);
    }
  }
  if (rank > 0) {
    for (int w = my_w0 + warp_id; w < my_w1; w += num_warps_grid) {
      if constexpr (UseQ8) {
        store_u4_volatile(my_slot, 33 * w + lane, zero);
        if (lane == 0) store_u4_volatile(my_slot, 33 * w + 32, zero);
      } else {
        store_u4_volatile(my_slot, 64 * w + 2 * lane, zero);
        store_u4_volatile(my_slot, 64 * w + 2 * lane + 1, zero);
      }
    }
  }

  pace_signal<Release>(params.signal_ptrs, rank, pace_dep(rank, 5), params.max_blocks, kRingRsPhase0 + 5, flag);
  if (threadIdx.x == 0) {
    if constexpr (Release) {
      store_release_i32(self_signal + flag_offset(blockIdx.x, params.max_blocks, WorldSize), flag);
    } else {
      store_volatile_i32(self_signal + flag_offset(blockIdx.x, params.max_blocks, WorldSize), flag);
    }
  }
  debug_commit_per_block_epoch(epoch_slot, epoch);
}

// Variant 22: Unpaced 2-phase RS+AG packed INT8-g64 (ZERO pacing barriers/credits, only 2 PCIe RTTs, 0.516x bytes).
template <typename T>
__global__ __launch_bounds__(1024, 1) void ipc_rsag_staged_q8pack_kernel(
    const PushOneshotParamData<T> __grid_constant__ params) {
  constexpr int WorldSize = 4;
  int32_t* epoch_slot = params.epoch_slots + blockIdx.x;
  int epoch = advance_scratch_epoch(params.scratch_state, epoch_slot);
  const int stage_offset = epoch * params.epoch_stride_packs;

  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int num_warps_grid = (gridDim.x * blockDim.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int lg = lane >> 2;

  const int total_warps = params.num_packs / 64;
  const int part_w = total_warps / WorldSize;
  const int rank = params.rank;
  const int my_w0 = rank * part_w;
  const int my_w1 = (rank == WorldSize - 1) ? total_warps : my_w0 + part_w;

  uint4 const* input = reinterpret_cast<uint4 const*>(params.input);
  uint4* output = reinterpret_cast<uint4*>(params.output);
  uint4* local_buffer = reinterpret_cast<uint4*>(params.tmp_ptrs[rank]);
  const uint4 zero = {0u, 0u, 0u, 0u};

  // Phase 1 (RS): push each non-self owner slice to its owner (no inter-pass barrier).
#pragma unroll
  for (int p = 0; p < WorldSize - 1; ++p) {
    const int target = (rank + 1 + p) % WorldSize;
    const int tw0 = target * part_w;
    const int tw1 = (target == WorldSize - 1) ? total_warps : tw0 + part_w;
    uint4* tslot = reinterpret_cast<uint4*>(params.tmp_ptrs[target]) + stage_offset + rank * params.rank_stride_packs;
    for (int w = tw0 + warp_id; w < tw1; w += num_warps_grid) {
      float v[16];
      q8_unpack2<T>(input[64 * w + 2 * lane], input[64 * w + 2 * lane + 1], v);
      uint4 d, sc;
      float my_s;
      q8p_quant_warp(v, lane, d, sc, my_s);
      store_u4_volatile(tslot, 33 * w + lane, d);
      if (lane == 0) store_u4_volatile(tslot, 33 * w + 32, sc);
    }
  }

  // Reduce owned slice + push quantized sum to all 3 peers immediately (AG).
  for (int w = my_w0 + warp_id; w < my_w1; w += num_warps_grid) {
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
#pragma unroll
    for (int peer = 0; peer < WorldSize; ++peer) {
      float v[16];
      if (peer == rank) {
        q8_unpack2<T>(input[64 * w + 2 * lane], input[64 * w + 2 * lane + 1], v);
      } else {
        uint4* pslot = local_buffer + stage_offset + peer * params.rank_stride_packs;
        uint4 d;
        do {
          d = load_u4_volatile(pslot, 33 * w + lane);
        } while (q8_has_zero_byte_u4(d));
        uint4 sp = zero;
        if (lane == 0) {
          do {
            sp = load_u4_volatile(pslot, 33 * w + 32);
          } while (has_pos_zero_u4_16(sp));
        }
        float s = q8p_extract_scale(sp, lg);
        q8p_decode16(d, s, v);
        store_u4_volatile(pslot, 33 * w + lane, zero);
        if (lane == 0) store_u4_volatile(pslot, 33 * w + 32, zero);
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) acc[i] += v[i];
    }
    uint4 d, sc;
    float my_s;
    q8p_quant_warp(acc, lane, d, sc, my_s);
#pragma unroll
    for (int p = 0; p < WorldSize - 1; ++p) {
      const int target = (rank + 1 + p) % WorldSize;
      uint4* tslot = reinterpret_cast<uint4*>(params.tmp_ptrs[target]) + stage_offset + rank * params.rank_stride_packs;
      store_u4_volatile(tslot, 33 * w + lane, d);
      if (lane == 0) store_u4_volatile(tslot, 33 * w + 32, sc);
    }
    float o[16];
    q8p_decode16(d, my_s, o);
    uint4 oa, ob;
    q8_pack2<T>(o, oa, ob);
    output[64 * w + 2 * lane] = oa;
    output[64 * w + 2 * lane + 1] = ob;
  }

  // Gather non-owned slices from their owners and clear.
  for (int w = warp_id; w < total_warps; w += num_warps_grid) {
    int owner = (part_w > 0) ? (w / part_w) : 3;
    if (owner > 3) owner = 3;
    if (owner == rank) continue;
    uint4* oslot = local_buffer + stage_offset + owner * params.rank_stride_packs;
    uint4 d;
    do {
      d = load_u4_volatile(oslot, 33 * w + lane);
    } while (q8_has_zero_byte_u4(d));
    uint4 sp = zero;
    if (lane == 0) {
      do {
        sp = load_u4_volatile(oslot, 33 * w + 32);
      } while (has_pos_zero_u4_16(sp));
    }
    float s = q8p_extract_scale(sp, lg);
    float o[16];
    q8p_decode16(d, s, o);
    store_u4_volatile(oslot, 33 * w + lane, zero);
    if (lane == 0) store_u4_volatile(oslot, 33 * w + 32, zero);
    uint4 oa, ob;
    q8_pack2<T>(o, oa, ob);
    output[64 * w + 2 * lane] = oa;
    output[64 * w + 2 * lane + 1] = ob;
  }
}

// Variant 23: 1-shot all-to-all packed INT8-g64 (ONLY 1 PCIe RTT, ZERO barriers, 1x quant noise, 4-rank bit-identical).
template <typename T>
__global__ __launch_bounds__(1024, 1) void ipc_oneshot_q8pack_kernel(
    const PushOneshotParamData<T> __grid_constant__ params) {
  constexpr int WorldSize = 4;
  int32_t* epoch_slot = params.epoch_slots + blockIdx.x;
  int epoch = advance_scratch_epoch(params.scratch_state, epoch_slot);
  const int stage_offset = epoch * params.epoch_stride_packs;

  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int num_warps_grid = (gridDim.x * blockDim.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int lg = lane >> 2;

  const int total_warps = params.num_packs / 64;
  const int rank = params.rank;

  uint4 const* input = reinterpret_cast<uint4 const*>(params.input);
  uint4* output = reinterpret_cast<uint4*>(params.output);
  uint4* local_buffer = reinterpret_cast<uint4*>(params.tmp_ptrs[rank]);
  const uint4 zero = {0u, 0u, 0u, 0u};

  // Quantize each warp ONCE and push to all 3 peers.
  for (int w = warp_id; w < total_warps; w += num_warps_grid) {
    float v[16];
    q8_unpack2<T>(input[64 * w + 2 * lane], input[64 * w + 2 * lane + 1], v);
    uint4 d, sc;
    float my_s;
    q8p_quant_warp(v, lane, d, sc, my_s);
#pragma unroll
    for (int p = 0; p < WorldSize - 1; ++p) {
      const int target = (rank + 1 + p) % WorldSize;
      uint4* tslot = reinterpret_cast<uint4*>(params.tmp_ptrs[target]) + stage_offset + rank * params.rank_stride_packs;
      store_u4_volatile(tslot, 33 * w + lane, d);
      if (lane == 0) store_u4_volatile(tslot, 33 * w + 32, sc);
    }
  }

  // Wait for all 3 peers, sum in fixed rank order 0,1,2,3 (using quantized self for exact 4-rank bit-identity), clear.
  for (int w = warp_id; w < total_warps; w += num_warps_grid) {
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
#pragma unroll
    for (int peer = 0; peer < WorldSize; ++peer) {
      float v[16];
      if (peer == rank) {
        float raw[16];
        q8_unpack2<T>(input[64 * w + 2 * lane], input[64 * w + 2 * lane + 1], raw);
        uint4 d, sc;
        float my_s;
        q8p_quant_warp(raw, lane, d, sc, my_s);
        q8p_decode16(d, my_s, v);
      } else {
        uint4* pslot = local_buffer + stage_offset + peer * params.rank_stride_packs;
        uint4 d;
        do {
          d = load_u4_volatile(pslot, 33 * w + lane);
        } while (q8_has_zero_byte_u4(d));
        uint4 sp = zero;
        if (lane == 0) {
          do {
            sp = load_u4_volatile(pslot, 33 * w + 32);
          } while (has_pos_zero_u4_16(sp));
        }
        float s = q8p_extract_scale(sp, lg);
        q8p_decode16(d, s, v);
        store_u4_volatile(pslot, 33 * w + lane, zero);
        if (lane == 0) store_u4_volatile(pslot, 33 * w + 32, zero);
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) acc[i] += v[i];
    }
    uint4 oa, ob;
    q8_pack2<T>(acc, oa, ob);
    output[64 * w + 2 * lane] = oa;
    output[64 * w + 2 * lane + 1] = ob;
  }
}

template <typename T>
cudaError_t all_reduce_bw80(const T* input, T* output, int64_t numel, const PeerViews& views, int rank,
                            int world_size, int max_blocks, int64_t max_numel, int blocks, int threads, int variant,
                            bool use_pdl, cudaStream_t stream) {
  if (!is_bw80_variant(variant)) {
    return all_reduce_q8x<T>(input, output, numel, views, rank, world_size, max_blocks, max_numel, blocks, threads,
                             variant, use_pdl, stream);
  }
  if (world_size != 4 || numel % 512 != 0 || threads % 32 != 0) return cudaErrorInvalidValue;
  using Traits = PackTraits<T>;
  PushOneshotParamData<T> params{};
  for (int peer = 0; peer < world_size; ++peer) {
    params.tmp_ptrs[peer] = views.block[peer];
    params.signal_ptrs[peer] = views.signal[peer];
  }
  params.input = input;
  params.output = output;
  params.epoch_slots = views.self_signal;
  params.scratch_state = views.self_signal + scratch_state_offset(max_blocks, world_size, ScratchRegion::kBlock);
  params.num_packs = static_cast<int>(numel / Traits::kPackElems);
  params.rank_stride_packs = static_cast<int>(max_numel / Traits::kPackElems);
  params.epoch_stride_packs = world_size * params.rank_stride_packs;
  params.rank = rank;
  params.max_blocks = max_blocks;
  const dim3 grid(static_cast<unsigned>(blocks));
  const dim3 cta(static_cast<unsigned>(threads));
  switch (variant) {
    case kVariantPaceQ8PackRel:
      return launch(ipc_rsag_pace_q8pack_kernel<T, true, 0, false>, grid, cta, stream, false, params);
    case kVariantPaceQ8PackL4:
      return launch(ipc_rsag_pace_q8pack_kernel<T, false, 4, false>, grid, cta, stream, false, params);
    case kVariantPaceQ8PackL0:
      return launch(ipc_rsag_pace_q8pack_kernel<T, false, 0, false>, grid, cta, stream, false, params);
    case kVariantPaceFP8Rel:
      return launch(ipc_rsag_pace_q8pack_kernel<T, true, 0, true>, grid, cta, stream, false, params);
    case kVariantPaceLeaf0BF16Rel:
      return launch(ipc_rsag_pace_leaf0_kernel<T, false, true>, grid, cta, stream, false, params);
    case kVariantPaceLeaf0BF16Lax:
      return launch(ipc_rsag_pace_leaf0_kernel<T, false, false>, grid, cta, stream, false, params);
    case kVariantPaceLeaf0Q8Rel:
      return launch(ipc_rsag_pace_leaf0_kernel<T, true, true>, grid, cta, stream, false, params);
    case kVariantPaceLeaf0Q8Lax:
      return launch(ipc_rsag_pace_leaf0_kernel<T, true, false>, grid, cta, stream, false, params);
    case kVariantStagedQ8Pack:
      return launch(ipc_rsag_staged_q8pack_kernel<T>, grid, cta, stream, false, params);
    case kVariantOneShotQ8Pack:
      return launch(ipc_oneshot_q8pack_kernel<T>, grid, cta, stream, false, params);
    default:
      return cudaErrorInvalidValue;
  }
}

}  // namespace pcie_ipc_rtx
}  // namespace comm
}  // namespace flashinfer

#endif  // FLASHINFER_COMM_PCIE_IPC_ALL_REDUCE_RTX_BW80_CUH_
