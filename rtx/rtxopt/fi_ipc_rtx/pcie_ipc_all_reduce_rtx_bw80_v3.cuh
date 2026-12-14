#ifndef FLASHINFER_COMM_PCIE_IPC_ALL_REDUCE_RTX_BW80_V3_CUH_
#define FLASHINFER_COMM_PCIE_IPC_ALL_REDUCE_RTX_BW80_V3_CUH_

#include "pcie_ipc_all_reduce_rtx_bw80_v2.cuh"

namespace flashinfer {
namespace comm {
namespace pcie_ipc_rtx {

constexpr int kVariantQ8AlignL0 = 28;
constexpr int kVariantQ8AlignRelL2 = 29;
constexpr int kVariantQ4AlignL0 = 30;
constexpr int kVariantQ4AlignRel = 31;
constexpr int kVariantFP6AlignL0 = 32;
constexpr int kVariantFP6AlignRel = 33;
constexpr int kVariantCountBw80V3 = 34;

inline bool is_bw80_v3_variant(int v) {
  return v >= kVariantQ8AlignL0 && v < kVariantCountBw80V3;
}

__device__ __forceinline__ uint2 load_u2_volatile(const uint2* ptr, int idx) {
  uint2 v;
  asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(ptr + idx));
  return v;
}

__device__ __forceinline__ void store_u2_volatile(uint2* ptr, int idx, uint2 v) {
  asm volatile("st.volatile.global.v2.u32 [%0], {%1, %2};"
               :
               : "l"(ptr + idx), "r"(v.x), "r"(v.y));
}

__device__ __forceinline__ bool q4_has_zero_byte_u32(uint32_t w) {
  return ((w - 0x01010101u) & ~w & 0x80808080u) != 0u;
}

__device__ __forceinline__ bool q4_has_zero_byte_u2(uint2 d) {
  return q4_has_zero_byte_u32(d.x) || q4_has_zero_byte_u32(d.y);
}

// Symmetric INT4-g32 (+8 offset into [1..15], ZERO 0x00 bytes possible):
// 2 consecutive lanes = 32 elements -> 16 groups per warp (512 elems).
// Data: uint2 (8B) per lane = 256B per warp (2x 128B PCIe TLPs).
// Scales: 16 bf16 scales = 32B (2x uint4) per warp: lane 0 gets groups 0..7, lane 16 gets groups 8..15.
__device__ __forceinline__ void q4p_quant_warp(const float (&v)[16], int lane, uint2& data_u2, uint4& sc_half,
                                               float& my_s) {
  float m = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) m = q8_nmax(m, fabsf(v[i]));
  m = q8_nmax(m, __shfl_xor_sync(0xffffffffu, m, 1, 2));
  __nv_bfloat16 bs = __float2bfloat16_rn(m * (1.0f / 7.0f));
  float s = __bfloat162float(bs);
  uint32_t sbits = static_cast<uint32_t>(__bfloat16_as_ushort(bs));
  if (s == 0.0f) sbits = 0x8000u;
  my_s = s;
  const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;

  uint32_t wx = 0u, wy = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float qf = rintf(v[i] * inv_s);
    int qi = static_cast<int>(fminf(fmaxf(qf, -7.0f), 7.0f)) + 8;
    wx |= static_cast<uint32_t>(qi) << (4 * i);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float qf = rintf(v[8 + i] * inv_s);
    int qi = static_cast<int>(fminf(fmaxf(qf, -7.0f), 7.0f)) + 8;
    wy |= static_cast<uint32_t>(qi) << (4 * i);
  }
  data_u2 = make_uint2(wx, wy);

  // Collect 8 scales for low half (lanes 0,2,4,6,8,10,12,14) on lane 0, and high half (16..30) on lane 16.
  const int base_lane = (lane & 16);
  uint32_t s0 = __shfl_sync(0xffffffffu, sbits, base_lane + 0);
  uint32_t s1 = __shfl_sync(0xffffffffu, sbits, base_lane + 2);
  uint32_t s2 = __shfl_sync(0xffffffffu, sbits, base_lane + 4);
  uint32_t s3 = __shfl_sync(0xffffffffu, sbits, base_lane + 6);
  uint32_t s4 = __shfl_sync(0xffffffffu, sbits, base_lane + 8);
  uint32_t s5 = __shfl_sync(0xffffffffu, sbits, base_lane + 10);
  uint32_t s6 = __shfl_sync(0xffffffffu, sbits, base_lane + 12);
  uint32_t s7 = __shfl_sync(0xffffffffu, sbits, base_lane + 14);
  sc_half = make_uint4(s0 | (s1 << 16), s2 | (s3 << 16), s4 | (s5 << 16), s6 | (s7 << 16));
}

__device__ __forceinline__ float q4p_extract_scale(uint4 sp_half, int lane) {
  const int src = (lane & 16);
  const int lg = (lane >> 1) & 7;
  uint32_t spx = __shfl_sync(0xffffffffu, sp_half.x, src);
  uint32_t spy = __shfl_sync(0xffffffffu, sp_half.y, src);
  uint32_t spz = __shfl_sync(0xffffffffu, sp_half.z, src);
  uint32_t spw = __shfl_sync(0xffffffffu, sp_half.w, src);
  uint32_t pair = (lg < 2) ? spx : ((lg < 4) ? spy : ((lg < 6) ? spz : spw));
  uint16_t bits = static_cast<uint16_t>((lg & 1) ? (pair >> 16) : (pair & 0xffffu));
  return q8_scale_from_bits(bits);
}

__device__ __forceinline__ void q4p_decode16(uint2 d, float s, float (&out)[16]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int q = static_cast<int>((d.x >> (4 * i)) & 0xfu) - 8;
    out[i] = static_cast<float>(q) * s;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int q = static_cast<int>((d.y >> (4 * i)) & 0xfu) - 8;
    out[8 + i] = static_cast<float>(q) * s;
  }
}

template <typename T, bool Release, int Lead>
__global__ __launch_bounds__(1024, 1) void ipc_rsag_q4align_kernel(
    const PushOneshotParamData<T> __grid_constant__ params) {
  constexpr int WorldSize = 4;
  constexpr int kMaxReg = 4;
  __shared__ uint4 sh_sc[64];

  int32_t* self_signal = reinterpret_cast<int32_t*>(params.signal_ptrs[params.rank]);
  int flag = static_cast<int32_t>(
      static_cast<uint32_t>(load_acquire_i32(self_signal + flag_offset(blockIdx.x, params.max_blocks, WorldSize))) +
      1u);
  int32_t* epoch_slot = params.epoch_slots + blockIdx.x;
  int epoch = advance_scratch_epoch(params.scratch_state, epoch_slot);
  const int stage_offset = epoch * params.epoch_stride_packs;

  const int lane = threadIdx.x & 31;
  const int local_warp = threadIdx.x >> 5;
  const int block_warps = blockDim.x >> 5;

  const int total_warps = params.num_packs / 64;
  const int scale_base = 16 * total_warps;
  const int part_w = total_warps / WorldSize;
  const int rank = params.rank;
  const int my_w0 = rank * part_w;
  const int my_w1 = (rank == WorldSize - 1) ? total_warps : my_w0 + part_w;

  uint4 const* input = reinterpret_cast<uint4 const*>(params.input);
  uint4* output = reinterpret_cast<uint4*>(params.output);
  uint4* local_buffer = reinterpret_cast<uint4*>(params.tmp_ptrs[rank]);
  uint4* my_slot = local_buffer + stage_offset + rank * params.rank_stride_packs;
  uint2* my_slot_u2 = reinterpret_cast<uint2*>(my_slot);
  const uint4 zero = {0u, 0u, 0u, 0u};
  const uint2 zero2 = {0u, 0u};

  auto block_range = [&](int w0, int w1, int& bw0, int& bw1) {
    int n = w1 - w0;
    bw0 = w0 + (n * static_cast<int>(blockIdx.x)) / static_cast<int>(gridDim.x);
    bw1 = w0 + (n * static_cast<int>(blockIdx.x + 1)) / static_cast<int>(gridDim.x);
  };

  pace_wait<Release>(self_signal, pace_pred(rank, 5), params.max_blocks, kRingRsPhase0 + 5,
                     static_cast<int32_t>(static_cast<uint32_t>(flag) - 1u));

  // Reduce-scatter: 3 paced passes.
#pragma unroll
  for (int p = 0; p < WorldSize - 1; ++p) {
    if (p > 0) {
      pace_wait<Release>(self_signal, pace_pred(rank, p - 1), params.max_blocks, kRingRsPhase0 + p - 1, flag);
    }
    const int target = (rank + 1 + p) % WorldSize;
    const int tw0 = target * part_w;
    const int tw1 = (target == WorldSize - 1) ? total_warps : tw0 + part_w;
    int bw0, bw1;
    block_range(tw0, tw1, bw0, bw1);
    const int bw_mid = bw1 - ((bw1 - bw0) * Lead) / 8;
    uint4* tslot = reinterpret_cast<uint4*>(params.tmp_ptrs[target]) + stage_offset + rank * params.rank_stride_packs;
    uint2* tslot_u2 = reinterpret_cast<uint2*>(tslot);

    auto send_chunk = [&](int c0, int c1) {
      for (int base = c0; base < c1; base += block_warps) {
        int cnt = (c1 - base < block_warps) ? (c1 - base) : block_warps;
        int w = base + local_warp;
        if (local_warp < cnt) {
          float v[16];
          q8_unpack2<T>(input[64 * w + 2 * lane], input[64 * w + 2 * lane + 1], v);
          uint2 d;
          uint4 sc;
          float my_s;
          q4p_quant_warp(v, lane, d, sc, my_s);
          store_u2_volatile(tslot_u2, 32 * w + lane, d);
          if (lane == 0) sh_sc[2 * local_warp] = sc;
          if (lane == 16) sh_sc[2 * local_warp + 1] = sc;
        }
        __syncthreads();
        if (threadIdx.x < 2 * cnt) {
          store_u4_volatile(tslot, scale_base + 2 * base + threadIdx.x, sh_sc[threadIdx.x]);
        }
        __syncthreads();
      }
    };

    send_chunk(bw0, bw_mid);
    pace_signal<Release>(params.signal_ptrs, rank, pace_dep(rank, p), params.max_blocks, kRingRsPhase0 + p, flag);
    send_chunk(bw_mid, bw1);
  }

  // Owner reduce: cache quantized reduced (d, sc) in registers for zero-DRAM AG!
  int my_bw0, my_bw1;
  block_range(my_w0, my_w1, my_bw0, my_bw1);
  uint2 reg_d[kMaxReg];
  uint4 reg_sc[kMaxReg];
  int iter = 0;
  for (int base = my_bw0; base < my_bw1; base += block_warps, ++iter) {
    int cnt = (my_bw1 - base < block_warps) ? (my_bw1 - base) : block_warps;
    int w = base + local_warp;
    if (local_warp < cnt) {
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
          uint2* pslot_u2 = reinterpret_cast<uint2*>(pslot);
          uint2 d;
          do {
            d = load_u2_volatile(pslot_u2, 32 * w + lane);
          } while (q4_has_zero_byte_u2(d));
          uint4 sp = zero;
          if (lane == 0) {
            do { sp = load_u4_volatile(pslot, scale_base + 2 * w); } while (has_pos_zero_u4_16(sp));
          } else if (lane == 16) {
            do { sp = load_u4_volatile(pslot, scale_base + 2 * w + 1); } while (has_pos_zero_u4_16(sp));
          }
          float s = q4p_extract_scale(sp, lane);
          q4p_decode16(d, s, v);
          store_u2_volatile(pslot_u2, 32 * w + lane, zero2);
          if (lane == 0) store_u4_volatile(pslot, scale_base + 2 * w, zero);
          else if (lane == 16) store_u4_volatile(pslot, scale_base + 2 * w + 1, zero);
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] += v[i];
      }
      uint2 d;
      uint4 sc;
      float my_s;
      q4p_quant_warp(acc, lane, d, sc, my_s);
      if (iter < kMaxReg) {
        reg_d[iter] = d;
        reg_sc[iter] = sc;
      } else {
        store_u2_volatile(my_slot_u2, 32 * w + lane, d);
        if (lane == 0) store_u4_volatile(my_slot, scale_base + 2 * w, sc);
        else if (lane == 16) store_u4_volatile(my_slot, scale_base + 2 * w + 1, sc);
      }
      float o[16];
      q4p_decode16(d, my_s, o);
      uint4 oa, ob;
      q8_pack2<T>(o, oa, ob);
      output[64 * w + 2 * lane] = oa;
      output[64 * w + 2 * lane + 1] = ob;
    }
  }

  // All-gather: 3 paced passes from registers!
#pragma unroll
  for (int p = 0; p < WorldSize - 1; ++p) {
    const int q = WorldSize - 1 + p;
    pace_wait<Release>(self_signal, pace_pred(rank, q - 1), params.max_blocks, kRingRsPhase0 + q - 1, flag);
    const int target = (rank + 1 + p) % WorldSize;
    const int bw_mid = my_bw1 - ((my_bw1 - my_bw0) * Lead) / 8;
    uint4* tslot = reinterpret_cast<uint4*>(params.tmp_ptrs[target]) + stage_offset + rank * params.rank_stride_packs;
    uint2* tslot_u2 = reinterpret_cast<uint2*>(tslot);

    int cur_iter = 0;
    bool signaled = false;
    for (int base = my_bw0; base < my_bw1; base += block_warps, ++cur_iter) {
      if (!signaled && base >= bw_mid) {
        pace_signal<Release>(params.signal_ptrs, rank, pace_dep(rank, q), params.max_blocks, kRingRsPhase0 + q, flag);
        signaled = true;
      }
      int cnt = (my_bw1 - base < block_warps) ? (my_bw1 - base) : block_warps;
      int w = base + local_warp;
      if (local_warp < cnt) {
        uint2 d = (cur_iter < kMaxReg) ? reg_d[cur_iter] : load_u2_volatile(my_slot_u2, 32 * w + lane);
        store_u2_volatile(tslot_u2, 32 * w + lane, d);
        if (lane == 0) {
          sh_sc[2 * local_warp] = (cur_iter < kMaxReg) ? reg_sc[cur_iter] : load_u4_volatile(my_slot, scale_base + 2 * w);
        } else if (lane == 16) {
          sh_sc[2 * local_warp + 1] = (cur_iter < kMaxReg) ? reg_sc[cur_iter] : load_u4_volatile(my_slot, scale_base + 2 * w + 1);
        }
      }
      __syncthreads();
      if (threadIdx.x < 2 * cnt) {
        store_u4_volatile(tslot, scale_base + 2 * base + threadIdx.x, sh_sc[threadIdx.x]);
      }
      __syncthreads();
    }
    if (!signaled) {
      pace_signal<Release>(params.signal_ptrs, rank, pace_dep(rank, q), params.max_blocks, kRingRsPhase0 + q, flag);
    }
  }

  // Consume non-owned slices and clear.
  for (int owner = 0; owner < WorldSize; ++owner) {
    if (owner == rank) continue;
    int ow0 = owner * part_w;
    int ow1 = (owner == WorldSize - 1) ? total_warps : ow0 + part_w;
    int bw0, bw1;
    block_range(ow0, ow1, bw0, bw1);
    uint4* oslot = local_buffer + stage_offset + owner * params.rank_stride_packs;
    uint2* oslot_u2 = reinterpret_cast<uint2*>(oslot);
    for (int base = bw0; base < bw1; base += block_warps) {
      int cnt = (bw1 - base < block_warps) ? (bw1 - base) : block_warps;
      int w = base + local_warp;
      if (local_warp < cnt) {
        uint2 d;
        do {
          d = load_u2_volatile(oslot_u2, 32 * w + lane);
        } while (q4_has_zero_byte_u2(d));
        uint4 sp = zero;
        if (lane == 0) {
          do { sp = load_u4_volatile(oslot, scale_base + 2 * w); } while (has_pos_zero_u4_16(sp));
        } else if (lane == 16) {
          do { sp = load_u4_volatile(oslot, scale_base + 2 * w + 1); } while (has_pos_zero_u4_16(sp));
        }
        float s = q4p_extract_scale(sp, lane);
        float o[16];
        q4p_decode16(d, s, o);
        store_u2_volatile(oslot_u2, 32 * w + lane, zero2);
        if (lane == 0) store_u4_volatile(oslot, scale_base + 2 * w, zero);
        else if (lane == 16) store_u4_volatile(oslot, scale_base + 2 * w + 1, zero);
        uint4 oa, ob;
        q8_pack2<T>(o, oa, ob);
        output[64 * w + 2 * lane] = oa;
        output[64 * w + 2 * lane + 1] = ob;
      }
    }
  }

  if (iter > kMaxReg) {
    for (int w = my_bw0 + local_warp; w < my_bw1; w += block_warps) {
      store_u2_volatile(my_slot_u2, 32 * w + lane, zero2);
      if (lane == 0) store_u4_volatile(my_slot, scale_base + 2 * w, zero);
      else if (lane == 16) store_u4_volatile(my_slot, scale_base + 2 * w + 1, zero);
    }
  }
  if (threadIdx.x == 0) {
    store_release_i32(self_signal + flag_offset(blockIdx.x, params.max_blocks, WorldSize), flag);
  }
  debug_commit_per_block_epoch(epoch_slot, epoch);
}


__device__ __forceinline__ uint32_t load_u32_volatile(const uint32_t* ptr, int idx) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr + idx));
  return v;
}

__device__ __forceinline__ void store_u32_volatile(uint32_t* ptr, int idx, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" : : "l"(ptr + idx), "r"(v));
}

__device__ __forceinline__ uint32_t fp6_e2m3_encode1(float x) {
  uint32_t sign = (x < 0.0f) ? 32u : 0u;
  float a = fabsf(x) * 7.5f;
  uint32_t e, m;
  if (a < 0.9375f) {
    m = static_cast<uint32_t>(rintf(a * 8.0f));
    e = (m >= 8u) ? 1u : 0u;
    m &= 7u;
  } else if (a < 1.9375f) {
    m = static_cast<uint32_t>(rintf((a - 1.0f) * 8.0f));
    e = (m >= 8u) ? 2u : 1u;
    m &= 7u;
  } else if (a < 3.875f) {
    m = static_cast<uint32_t>(rintf((a - 2.0f) * 4.0f));
    e = (m >= 8u) ? 3u : 2u;
    m &= 7u;
  } else {
    float mf = rintf((a - 4.0f) * 2.0f);
    m = static_cast<uint32_t>(fminf(fmaxf(mf, 0.0f), 7.0f));
    e = 3u;
  }
  uint32_t c = sign | (e << 3) | m;
  return (c == 0u) ? 32u : c;  // map +0.0 -> -0.0 (0b100000) so NO 6-bit code is 0 -> NO u32 word is 0!
}

__device__ __forceinline__ float fp6_e2m3_decode1(uint32_t c, float s) {
  uint32_t mag = c & 31u;
  if (mag == 0u) return 0.0f;
  uint32_t e = mag >> 3;
  uint32_t m = mag & 7u;
  float v = (e == 0u) ? (static_cast<float>(m) * (1.0f / 60.0f))
                      : (static_cast<float>((8u + m) << (e - 1u)) * (1.0f / 60.0f));
  return (c & 32u) ? (-v * s) : (v * s);
}

// FP6-E2M3 g64: 16x 6-bit = 96 bits/lane = uint2 (d0) + uint32_t (d1) = 384B/warp (3x 128B PCIe TLPs!) + 16B scales.
__device__ __forceinline__ void fp6_quant_warp(const float (&v)[16], int lane, uint2& d0, uint32_t& d1, uint4& sc_pack,
                                               float& my_s) {
  const int lg = lane >> 2;
  const unsigned gmask = 0xfu << (lg * 4);
  float m = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) m = q8_nmax(m, fabsf(v[i]));
  m = q8_nmax(m, __shfl_xor_sync(gmask, m, 1, 4));
  m = q8_nmax(m, __shfl_xor_sync(gmask, m, 2, 4));
  __nv_bfloat16 bs = __float2bfloat16_rn(m);
  float s = __bfloat162float(bs);
  uint32_t sbits = static_cast<uint32_t>(__bfloat16_as_ushort(bs));
  if (s == 0.0f) sbits = 0x8000u;
  my_s = s;
  const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;

  uint32_t c[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) c[i] = fp6_e2m3_encode1(v[i] * inv_s);

  // Pack 16 x 6b into 3 x u32 (w0: c0..c4 + low2(c5), w1: hi4(c5) + c6..c9 + low4(c10), w2: hi2(c10) + c11..c15)
  uint32_t w0 = c[0] | (c[1] << 6) | (c[2] << 12) | (c[3] << 18) | (c[4] << 24) | ((c[5] & 3u) << 30);
  uint32_t w1 = (c[5] >> 2) | (c[6] << 4) | (c[7] << 10) | (c[8] << 16) | (c[9] << 22) | ((c[10] & 15u) << 28);
  uint32_t w2 = (c[10] >> 4) | (c[11] << 2) | (c[12] << 8) | (c[13] << 14) | (c[14] << 20) | (c[15] << 26);
  d0 = make_uint2(w0, w1);
  d1 = w2;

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

__device__ __forceinline__ void fp6_decode16(uint2 d0, uint32_t d1, float s, float (&out)[16]) {
  uint32_t w0 = d0.x, w1 = d0.y, w2 = d1;
  uint32_t c[16];
  c[0] = w0 & 63u;
  c[1] = (w0 >> 6) & 63u;
  c[2] = (w0 >> 12) & 63u;
  c[3] = (w0 >> 18) & 63u;
  c[4] = (w0 >> 24) & 63u;
  c[5] = ((w0 >> 30) & 3u) | ((w1 & 15u) << 2);
  c[6] = (w1 >> 4) & 63u;
  c[7] = (w1 >> 10) & 63u;
  c[8] = (w1 >> 16) & 63u;
  c[9] = (w1 >> 22) & 63u;
  c[10] = ((w1 >> 28) & 15u) | ((w2 & 3u) << 4);
  c[11] = (w2 >> 2) & 63u;
  c[12] = (w2 >> 8) & 63u;
  c[13] = (w2 >> 14) & 63u;
  c[14] = (w2 >> 20) & 63u;
  c[15] = (w2 >> 26) & 63u;
#pragma unroll
  for (int i = 0; i < 16; ++i) out[i] = fp6_e2m3_decode1(c[i], s);
}

template <typename T, bool Release, int Lead>
__global__ __launch_bounds__(1024, 1) void ipc_rsag_fp6align_kernel(
    const PushOneshotParamData<T> __grid_constant__ params) {
  constexpr int WorldSize = 4;
  constexpr int kMaxReg = 4;
  __shared__ uint4 sh_sc[32];

  int32_t* self_signal = reinterpret_cast<int32_t*>(params.signal_ptrs[params.rank]);
  int flag = static_cast<int32_t>(
      static_cast<uint32_t>(load_acquire_i32(self_signal + flag_offset(blockIdx.x, params.max_blocks, WorldSize))) +
      1u);
  int32_t* epoch_slot = params.epoch_slots + blockIdx.x;
  int epoch = advance_scratch_epoch(params.scratch_state, epoch_slot);
  const int stage_offset = epoch * params.epoch_stride_packs;

  const int lane = threadIdx.x & 31;
  const int local_warp = threadIdx.x >> 5;
  const int block_warps = blockDim.x >> 5;
  const int lg = lane >> 2;

  const int total_warps = params.num_packs / 64;
  const int d1_base = 16 * total_warps;
  const int scale_base = 24 * total_warps;
  const int part_w = total_warps / WorldSize;
  const int rank = params.rank;
  const int my_w0 = rank * part_w;
  const int my_w1 = (rank == WorldSize - 1) ? total_warps : my_w0 + part_w;

  uint4 const* input = reinterpret_cast<uint4 const*>(params.input);
  uint4* output = reinterpret_cast<uint4*>(params.output);
  uint4* local_buffer = reinterpret_cast<uint4*>(params.tmp_ptrs[rank]);
  uint4* my_slot = local_buffer + stage_offset + rank * params.rank_stride_packs;
  uint2* my_d0 = reinterpret_cast<uint2*>(my_slot);
  uint32_t* my_d1 = reinterpret_cast<uint32_t*>(my_slot + d1_base);
  const uint4 zero = {0u, 0u, 0u, 0u};
  const uint2 zero2 = {0u, 0u};

  auto block_range = [&](int w0, int w1, int& bw0, int& bw1) {
    int n = w1 - w0;
    bw0 = w0 + (n * static_cast<int>(blockIdx.x)) / static_cast<int>(gridDim.x);
    bw1 = w0 + (n * static_cast<int>(blockIdx.x + 1)) / static_cast<int>(gridDim.x);
  };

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
    int bw0, bw1;
    block_range(tw0, tw1, bw0, bw1);
    const int bw_mid = bw1 - ((bw1 - bw0) * Lead) / 8;
    uint4* tslot = reinterpret_cast<uint4*>(params.tmp_ptrs[target]) + stage_offset + rank * params.rank_stride_packs;
    uint2* td0 = reinterpret_cast<uint2*>(tslot);
    uint32_t* td1 = reinterpret_cast<uint32_t*>(tslot + d1_base);

    auto send_chunk = [&](int c0, int c1) {
      for (int base = c0; base < c1; base += block_warps) {
        int cnt = (c1 - base < block_warps) ? (c1 - base) : block_warps;
        int w = base + local_warp;
        if (local_warp < cnt) {
          float v[16];
          q8_unpack2<T>(input[64 * w + 2 * lane], input[64 * w + 2 * lane + 1], v);
          uint2 d0;
          uint32_t d1;
          uint4 sc;
          float my_s;
          fp6_quant_warp(v, lane, d0, d1, sc, my_s);
          store_u2_volatile(td0, 32 * w + lane, d0);
          store_u32_volatile(td1, 32 * w + lane, d1);
          if (lane == 0) sh_sc[local_warp] = sc;
        }
        __syncthreads();
        if (threadIdx.x < cnt) {
          store_u4_volatile(tslot, scale_base + base + threadIdx.x, sh_sc[threadIdx.x]);
        }
        __syncthreads();
      }
    };

    send_chunk(bw0, bw_mid);
    pace_signal<Release>(params.signal_ptrs, rank, pace_dep(rank, p), params.max_blocks, kRingRsPhase0 + p, flag);
    send_chunk(bw_mid, bw1);
  }

  int my_bw0, my_bw1;
  block_range(my_w0, my_w1, my_bw0, my_bw1);
  uint2 reg_d0[kMaxReg];
  uint32_t reg_d1[kMaxReg];
  uint4 reg_sc[kMaxReg];
  int iter = 0;
  for (int base = my_bw0; base < my_bw1; base += block_warps, ++iter) {
    int cnt = (my_bw1 - base < block_warps) ? (my_bw1 - base) : block_warps;
    int w = base + local_warp;
    if (local_warp < cnt) {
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
          uint2* pd0 = reinterpret_cast<uint2*>(pslot);
          uint32_t* pd1 = reinterpret_cast<uint32_t*>(pslot + d1_base);
          uint2 d0;
          do { d0 = load_u2_volatile(pd0, 32 * w + lane); } while (d0.x == 0u || d0.y == 0u);
          uint32_t d1;
          do { d1 = load_u32_volatile(pd1, 32 * w + lane); } while (d1 == 0u);
          uint4 sp = zero;
          if (lane == 0) {
            do { sp = load_u4_volatile(pslot, scale_base + w); } while (has_pos_zero_u4_16(sp));
          }
          float s = q8p_extract_scale(sp, lg);
          fp6_decode16(d0, d1, s, v);
          store_u2_volatile(pd0, 32 * w + lane, zero2);
          store_u32_volatile(pd1, 32 * w + lane, 0u);
          if (lane == 0) store_u4_volatile(pslot, scale_base + w, zero);
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] += v[i];
      }
      uint2 d0;
      uint32_t d1;
      uint4 sc;
      float my_s;
      fp6_quant_warp(acc, lane, d0, d1, sc, my_s);
      if (iter < kMaxReg) {
        reg_d0[iter] = d0;
        reg_d1[iter] = d1;
        reg_sc[iter] = sc;
      } else {
        store_u2_volatile(my_d0, 32 * w + lane, d0);
        store_u32_volatile(my_d1, 32 * w + lane, d1);
        if (lane == 0) store_u4_volatile(my_slot, scale_base + w, sc);
      }
      float o[16];
      fp6_decode16(d0, d1, my_s, o);
      uint4 oa, ob;
      q8_pack2<T>(o, oa, ob);
      output[64 * w + 2 * lane] = oa;
      output[64 * w + 2 * lane + 1] = ob;
    }
  }

#pragma unroll
  for (int p = 0; p < WorldSize - 1; ++p) {
    const int q = WorldSize - 1 + p;
    pace_wait<Release>(self_signal, pace_pred(rank, q - 1), params.max_blocks, kRingRsPhase0 + q - 1, flag);
    const int target = (rank + 1 + p) % WorldSize;
    const int bw_mid = my_bw1 - ((my_bw1 - my_bw0) * Lead) / 8;
    uint4* tslot = reinterpret_cast<uint4*>(params.tmp_ptrs[target]) + stage_offset + rank * params.rank_stride_packs;
    uint2* td0 = reinterpret_cast<uint2*>(tslot);
    uint32_t* td1 = reinterpret_cast<uint32_t*>(tslot + d1_base);

    int cur_iter = 0;
    bool signaled = false;
    for (int base = my_bw0; base < my_bw1; base += block_warps, ++cur_iter) {
      if (!signaled && base >= bw_mid) {
        pace_signal<Release>(params.signal_ptrs, rank, pace_dep(rank, q), params.max_blocks, kRingRsPhase0 + q, flag);
        signaled = true;
      }
      int cnt = (my_bw1 - base < block_warps) ? (my_bw1 - base) : block_warps;
      int w = base + local_warp;
      if (local_warp < cnt) {
        uint2 d0 = (cur_iter < kMaxReg) ? reg_d0[cur_iter] : load_u2_volatile(my_d0, 32 * w + lane);
        uint32_t d1 = (cur_iter < kMaxReg) ? reg_d1[cur_iter] : load_u32_volatile(my_d1, 32 * w + lane);
        store_u2_volatile(td0, 32 * w + lane, d0);
        store_u32_volatile(td1, 32 * w + lane, d1);
        if (lane == 0) {
          sh_sc[local_warp] = (cur_iter < kMaxReg) ? reg_sc[cur_iter] : load_u4_volatile(my_slot, scale_base + w);
        }
      }
      __syncthreads();
      if (threadIdx.x < cnt) {
        store_u4_volatile(tslot, scale_base + base + threadIdx.x, sh_sc[threadIdx.x]);
      }
      __syncthreads();
    }
    if (!signaled) {
      pace_signal<Release>(params.signal_ptrs, rank, pace_dep(rank, q), params.max_blocks, kRingRsPhase0 + q, flag);
    }
  }

  for (int owner = 0; owner < WorldSize; ++owner) {
    if (owner == rank) continue;
    int ow0 = owner * part_w;
    int ow1 = (owner == WorldSize - 1) ? total_warps : ow0 + part_w;
    int bw0, bw1;
    block_range(ow0, ow1, bw0, bw1);
    uint4* oslot = local_buffer + stage_offset + owner * params.rank_stride_packs;
    uint2* od0 = reinterpret_cast<uint2*>(oslot);
    uint32_t* od1 = reinterpret_cast<uint32_t*>(oslot + d1_base);
    for (int base = bw0; base < bw1; base += block_warps) {
      int cnt = (bw1 - base < block_warps) ? (bw1 - base) : block_warps;
      int w = base + local_warp;
      if (local_warp < cnt) {
        uint2 d0;
        do { d0 = load_u2_volatile(od0, 32 * w + lane); } while (d0.x == 0u || d0.y == 0u);
        uint32_t d1;
        do { d1 = load_u32_volatile(od1, 32 * w + lane); } while (d1 == 0u);
        uint4 sp = zero;
        if (lane == 0) {
          do { sp = load_u4_volatile(oslot, scale_base + w); } while (has_pos_zero_u4_16(sp));
        }
        float s = q8p_extract_scale(sp, lg);
        float o[16];
        fp6_decode16(d0, d1, s, o);
        store_u2_volatile(od0, 32 * w + lane, zero2);
        store_u32_volatile(od1, 32 * w + lane, 0u);
        if (lane == 0) store_u4_volatile(oslot, scale_base + w, zero);
        uint4 oa, ob;
        q8_pack2<T>(o, oa, ob);
        output[64 * w + 2 * lane] = oa;
        output[64 * w + 2 * lane + 1] = ob;
      }
    }
  }

  if (iter > kMaxReg) {
    for (int w = my_bw0 + local_warp; w < my_bw1; w += block_warps) {
      store_u2_volatile(my_d0, 32 * w + lane, zero2);
      store_u32_volatile(my_d1, 32 * w + lane, 0u);
      if (lane == 0) store_u4_volatile(my_slot, scale_base + w, zero);
    }
  }
  if (threadIdx.x == 0) {
    store_release_i32(self_signal + flag_offset(blockIdx.x, params.max_blocks, WorldSize), flag);
  }
  debug_commit_per_block_epoch(epoch_slot, epoch);
}

template <typename T>
cudaError_t all_reduce_bw80_v3(const T* input, T* output, int64_t numel, const PeerViews& views, int rank,
                               int world_size, int max_blocks, int64_t max_numel, int blocks, int threads, int variant,
                               bool use_pdl, cudaStream_t stream) {
  if (!is_bw80_v3_variant(variant)) {
    return all_reduce_bw80_v2<T>(input, output, numel, views, rank, world_size, max_blocks, max_numel, blocks, threads,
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
    case kVariantQ8AlignL0:
      return launch(ipc_rsag_q8align_kernel<T, false, 0>, grid, cta, stream, false, params);
    case kVariantQ8AlignRelL2:
      return launch(ipc_rsag_q8align_kernel<T, true, 2>, grid, cta, stream, false, params);
    case kVariantQ4AlignL0:
      return launch(ipc_rsag_q4align_kernel<T, false, 0>, grid, cta, stream, false, params);
    case kVariantQ4AlignRel:
      return launch(ipc_rsag_q4align_kernel<T, true, 0>, grid, cta, stream, false, params);
    case kVariantFP6AlignL0:
      return launch(ipc_rsag_fp6align_kernel<T, false, 0>, grid, cta, stream, false, params);
    case kVariantFP6AlignRel:
      return launch(ipc_rsag_fp6align_kernel<T, true, 0>, grid, cta, stream, false, params);
    default:
      return cudaErrorInvalidValue;
  }
}

}  // namespace pcie_ipc_rtx
}  // namespace comm
}  // namespace flashinfer

#endif  // FLASHINFER_COMM_PCIE_IPC_ALL_REDUCE_RTX_BW80_V3_CUH_
