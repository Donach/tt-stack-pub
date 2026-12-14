// rtx-ar-q8 (tt-stack, not upstream): int8-wire variants of kPaceRel for the TP=4 RTX 3080 decode all-reduce.
//
// This header sits NEXT TO pcie_ipc_all_reduce_rtx.cuh and only includes it, so the served JIT module
// (pcie_ipc_comm_rtx_pace_v1, whose ninja depfile tracks that header) is never rebuilt by this lever. The q8 module
// (pcie_ipc_all_reduce_rtx_q8.cu -> pcie_ipc_comm_rtx_pace_q8_v1.so) is built on the dev host (build-q8.sh) and
// carries every base variant 0..11 unchanged plus:
//
//   kPaceQ8   = 12: kPaceRel's 2-shot with an int8 wire in BOTH phases. Reduce-scatter: each rank quantizes its own
//                   input chunk for owner t (symmetric int8, one bf16 scale per 128 elements, scale = bf16(absmax/127)),
//                   the owner keeps its own chunk exact, dequantizes the three peers and sums in fp32 in rank order
//                   0..3. All-gather: the owner quantizes the fp32 sum once and publishes int8 + scales; EVERY rank,
//                   the owner included, outputs bf16(q * scale), so the four ranks stay bit-identical.
//                   Wire: 130 B per 128 elements instead of 256 (0.508x).
//   kPaceQ8Ag = 13: bf16 reduce-scatter (kPaceRel's bytes), fp32 owner sum, int8 all-gather. One quantization;
//                   wire 0.754x.
//
// There is no partial-sum forwarding in this 2-shot (the reduce-scatter pushes raw inputs straight to the owner), so
// kPaceQ8 quantizes each contribution once and the sum once: never "re-quantize at each hop".
//
// Passes, pacing credits (st.release.sys / ld.acquire.sys, one peer per pass), phase slots, flag counter, epoch
// double buffer and scratch region (kBlock) are kPaceRel's, so q8 and every base variant mix call to call on one
// workspace (the warmup self-test interleaves them).
//
// Slot layout. Group g = elements [128g, 128g+128). Its bf16 footprint in a rank slot is packs [16g, 16g+16) (the
// bytes a bf16 kernel would use for those elements). The q8 kernels write ONLY inside the footprint of the group
// they move: int8 data of lane l (elements 128g+16l .. +15) at pack 16g+l, the scale (raw bf16 bits) at the first
// 2 bytes of pack 16g+8. So the "which (slot, chunk) pairs can be written concurrently" analysis of the bf16 kernels
// carries over unchanged, and kPaceQ8Ag's bf16 reduce-scatter and int8 all-gather never overlap in one slot.
//
// Sentinels. The workspace is zeroed at init and every consumer resets what it read to 0, as with the bf16 kernels.
// An int8 value q in [-127, 127] is stored as the byte (q ^ 0x80), which is never 0x00; a scale is stored as its bf16
// bits, and a zero scale is published as 0x8000 (-0.0), so a published scale is never 0x0000. A receiver polls its
// 16-byte data pack until no byte is 0 and lane 0 of the group polls the scale until it is non-zero; the two are
// independent stores, so no ordering between them is assumed.
//
// Thread mapping. 8 consecutive threads (one aligned 8-lane slice of a warp) own one group: lane l handles the 16
// elements of int8 pack l. Every chunk is a whole number of groups, the grid stride is a multiple of 8, so a group's
// 8 lanes always enter and leave each loop together and can use __shfl_*_sync with the group's lane mask.
//
// Numerics are fixed by IEEE intrinsics (the JIT flags include -use_fast_math): __fdiv_rn for absmax/127 and x/s,
// __float2int_rn (round half to even), __float2bfloat16_rn. q*s is exact in fp32 (7-bit q times 8-bit s), so FMA
// contraction cannot change a sum. tools/pd-split/rtx/rtxopt/ar_q8_ref.py reproduces the output bit for bit
// (except subnormal scales, which -ftz flushes; the self-test allows 1 bf16 ulp).
#ifndef FLASHINFER_COMM_PCIE_IPC_ALL_REDUCE_RTX_Q8_CUH_
#define FLASHINFER_COMM_PCIE_IPC_ALL_REDUCE_RTX_Q8_CUH_

#include "pcie_ipc_all_reduce_rtx.cuh"

namespace flashinfer {
namespace comm {
namespace pcie_ipc_rtx {

// Variant ids beyond the base header's kVariantCount (12); append-only, they cross the FFI boundary as ints.
constexpr int kVariantPaceQ8 = 12;
constexpr int kVariantPaceQ8Ag = 13;
constexpr int kVariantCountQ8 = 14;
constexpr int kQ8Group = 128;  // elements per scale
static_assert(kVariantCount == 12, "q8 ids assume the base header ends at kPaceL6 = 11");

__host__ __device__ constexpr bool is_q8_variant(int v) { return v == kVariantPaceQ8 || v == kVariantPaceQ8Ag; }

__device__ __forceinline__ void store_u16_volatile(uint16_t* addr, uint16_t value) {
  asm volatile("st.volatile.global.u16 [%1], %0;" ::"h"(value), "l"(addr));
}

__device__ __forceinline__ uint16_t load_u16_volatile(const uint16_t* addr) {
  uint16_t value;
  asm volatile("ld.volatile.global.u16 %0, [%1];" : "=h"(value) : "l"(addr));
  return value;
}

__device__ __forceinline__ bool q8_has_zero_byte_u32(uint32_t x) {
  return ((x - 0x01010101u) & ~x & 0x80808080u) != 0u;
}

__device__ __forceinline__ bool q8_has_zero_byte_u4(uint4 v) {
  return q8_has_zero_byte_u32(v.x) || q8_has_zero_byte_u32(v.y) || q8_has_zero_byte_u32(v.z) ||
         q8_has_zero_byte_u32(v.w);
}

__device__ __forceinline__ uint4* q8_data_ptr(uint4* slot, int g, int lane8) { return slot + 16 * g + lane8; }
__device__ __forceinline__ uint16_t* q8_scale_ptr(uint4* slot, int g) {
  return reinterpret_cast<uint16_t*>(slot + 16 * g + 8);
}

// NaN-propagating max (fmaxf drops NaN): a NaN anywhere in the group gives a NaN scale, hence a NaN group out.
__device__ __forceinline__ float q8_nmax(float a, float b) {
  return (a != a) ? a : ((b != b) ? b : fmaxf(a, b));
}

// Group absmax over the 8 lanes of this thread's group (16 values per lane).
__device__ __forceinline__ float q8_group_absmax(const float (&v)[16], unsigned gmask) {
  float m = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) m = q8_nmax(m, fabsf(v[i]));
  m = q8_nmax(m, __shfl_xor_sync(gmask, m, 1, 8));
  m = q8_nmax(m, __shfl_xor_sync(gmask, m, 2, 8));
  m = q8_nmax(m, __shfl_xor_sync(gmask, m, 4, 8));
  return m;
}

struct Q8Scale {
  float s;
  uint16_t bits;
};

__device__ __forceinline__ Q8Scale q8_make_scale(float absmax) {
  __nv_bfloat16 b = __float2bfloat16_rn(__fdiv_rn(absmax, 127.0f));
  Q8Scale r;
  r.s = __bfloat162float(b);
  r.bits = __bfloat16_as_ushort(b);
  if (r.s == 0.0f) {  // also a -ftz-flushed subnormal; never publish 0x0000 (the empty sentinel)
    r.s = 0.0f;
    r.bits = 0x8000u;
  }
  return r;
}

// 0x8000 is the published form of a zero scale: decode it as +0 (as the owner computes with), so q * s is +0 and the
// four ranks agree on the sign of zero too.
__device__ __forceinline__ float q8_scale_from_bits(uint16_t bits) {
  return bits == 0x8000u ? 0.0f : __bfloat162float(__ushort_as_bfloat16(bits));
}

__device__ __forceinline__ uint32_t q8_encode1(float x, float s) {
  int q = 0;
  if (s != 0.0f) {  // NaN s: x / NaN = NaN, cvt.rni NaN -> 0, and the NaN scale makes the group NaN on decode
    q = __float2int_rn(__fdiv_rn(x, s));
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
  }
  return (static_cast<uint32_t>(q) & 0xffu) ^ 0x80u;
}

__device__ __forceinline__ uint4 q8_encode16(const float (&v)[16], float s) {
  uint32_t w[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    w[k] = q8_encode1(v[4 * k], s) | (q8_encode1(v[4 * k + 1], s) << 8) | (q8_encode1(v[4 * k + 2], s) << 16) |
           (q8_encode1(v[4 * k + 3], s) << 24);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ void q8_decode16(uint4 d, float s, float (&v)[16]) {
  const uint32_t w[4] = {d.x, d.y, d.z, d.w};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int q = static_cast<int>(static_cast<int8_t>(static_cast<uint8_t>(((w[k] >> (8 * b)) & 0xffu) ^ 0x80u)));
      v[4 * k + b] = static_cast<float>(q) * s;  // exact
    }
  }
}

template <typename T>
__device__ __forceinline__ void q8_unpack2(uint4 a, uint4 b, float (&v)[16]) {
  const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float2 f = lane_to_float2<T>(w[k]);
    v[2 * k] = f.x;
    v[2 * k + 1] = f.y;
  }
}

template <typename T>
__device__ __forceinline__ void q8_pack2(const float (&v)[16], uint4& a, uint4& b) {
  uint32_t w[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) w[k] = float2_to_lane<T>(make_float2(v[2 * k], v[2 * k + 1]));
  a = make_uint4(w[0], w[1], w[2], w[3]);
  b = make_uint4(w[4], w[5], w[6], w[7]);
}

// Group range of rank r: [r*part, (r+1)*part), the last rank also takes the remainder (part == 0: all of it).
__device__ __forceinline__ int q8_group_begin(int r, int part) { return r * part; }
__device__ __forceinline__ int q8_group_end(int r, int part, int groups) {
  return r == 3 ? groups : (r + 1) * part;
}
__device__ __forceinline__ int q8_owner_of_group(int g, int part) {
  int owner = part > 0 ? g / part : 3;
  return owner < 3 ? owner : 3;
}

template <typename T, bool RsQ8, bool UsePdl>
__global__ __launch_bounds__(1024, 1) void ipc_rsag_pace_q8_kernel(
    const PushOneshotParamData<T> __grid_constant__ params) {
  static_assert(std::is_same_v<T, half> || std::is_same_v<T, nv_bfloat16>,
                "kPaceQ8 is instantiated for the 2-byte dtypes only");
  constexpr int WorldSize = 4;
  pdl_grid_sync_const<UsePdl>();

  int32_t* self_signal = reinterpret_cast<int32_t*>(params.signal_ptrs[params.rank]);
  int flag = static_cast<int32_t>(
      static_cast<uint32_t>(
          load_acquire_i32(self_signal + flag_offset(blockIdx.x, params.max_blocks, WorldSize))) +
      1u);
  int32_t* epoch_slot = params.epoch_slots + blockIdx.x;  // PER_BLOCK_EPOCH debug build only
  int epoch = advance_scratch_epoch(params.scratch_state, epoch_slot);
  const int stage_offset = epoch * params.epoch_stride_packs;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;  // multiple of 32 (host check)
  const int lane8 = threadIdx.x & 7;
  const unsigned gmask = 0xffu << (threadIdx.x & 24);

  const int groups = params.num_packs / 16;  // num_packs = numel / 8; numel % 128 == 0 (host check)
  const int part = groups / WorldSize;
  const int rank = params.rank;
  const int my_j0 = 8 * q8_group_begin(rank, part);
  const int my_j1 = 8 * q8_group_end(rank, part, groups);

  uint4 const* input = reinterpret_cast<uint4 const*>(params.input);
  uint4* output = reinterpret_cast<uint4*>(params.output);
  auto* local_buffer = reinterpret_cast<uint4*>(params.tmp_ptrs[rank]);
  uint4* my_slot = local_buffer + stage_offset + rank * params.rank_stride_packs;
  const uint4 zero = {0u, 0u, 0u, 0u};

  // Pass 0 follows pass 5 of the previous call into the same destination (kPace's rule).
  pace_wait<true>(self_signal, pace_pred(rank, 5), params.max_blocks, kRingRsPhase0 + 5,
                  static_cast<int32_t>(static_cast<uint32_t>(flag) - 1u));

  // Reduce-scatter: pass p pushes this rank's input chunk of owner (rank+1+p)%4 to that owner's slot `rank`.
#pragma unroll
  for (int p = 0; p < WorldSize - 1; ++p) {
    if (p > 0) {
      pace_wait<true>(self_signal, pace_pred(rank, p - 1), params.max_blocks, kRingRsPhase0 + p - 1, flag);
    }
    const int target = (rank + 1 + p) % WorldSize;
    const int j0 = 8 * q8_group_begin(target, part);
    const int j1 = 8 * q8_group_end(target, part, groups);
    uint4* tslot = reinterpret_cast<uint4*>(params.tmp_ptrs[target]) + stage_offset + rank * params.rank_stride_packs;
    for (int j = j0 + tid; j < j1; j += stride) {
      const int g = j >> 3;
      uint4 a = input[2 * j], b = input[2 * j + 1];
      if constexpr (RsQ8) {
        float v[16];
        q8_unpack2<T>(a, b, v);
        const Q8Scale sc = q8_make_scale(q8_group_absmax(v, gmask));
        store_u4_volatile(tslot, 16 * g + lane8, q8_encode16(v, sc.s));
        if (lane8 == 0) store_u16_volatile(q8_scale_ptr(tslot, g), sc.bits);
      } else {
        store_u4_volatile(tslot, 2 * j, clear_pos_zero_u4_16(a));
        store_u4_volatile(tslot, 2 * j + 1, clear_pos_zero_u4_16(b));
      }
    }
    pace_signal<true>(params.signal_ptrs, rank, pace_dep(rank, p), params.max_blocks, kRingRsPhase0 + p, flag);
  }

  // Owner reduce: fp32 sum in rank order (own chunk exact, peers as received), one quantization, stash for the AG,
  // own output = the dequantized stash (what every peer will output too).
  for (int j = my_j0 + tid; j < my_j1; j += stride) {
    const int g = j >> 3;
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
#pragma unroll
    for (int peer = 0; peer < WorldSize; ++peer) {
      float v[16];
      if (peer == rank) {
        q8_unpack2<T>(input[2 * j], input[2 * j + 1], v);
      } else {
        uint4* pslot = local_buffer + stage_offset + peer * params.rank_stride_packs;
        if constexpr (RsQ8) {
          uint4 d;
          do {
            d = load_u4_volatile(pslot, 16 * g + lane8);
          } while (q8_has_zero_byte_u4(d));
          uint32_t sbits = 0u;
          if (lane8 == 0) {
            do {
              sbits = load_u16_volatile(q8_scale_ptr(pslot, g));
            } while (sbits == 0u);
          }
          sbits = __shfl_sync(gmask, sbits, 0, 8);
          q8_decode16(d, q8_scale_from_bits(static_cast<uint16_t>(sbits)), v);
          store_u4_volatile(pslot, 16 * g + lane8, zero);
          if (lane8 == 0) store_u16_volatile(q8_scale_ptr(pslot, g), 0u);
        } else {
          uint4 a, b;
          do {
            a = load_u4_volatile(pslot, 2 * j);
          } while (has_pos_zero_u4_16(a));
          do {
            b = load_u4_volatile(pslot, 2 * j + 1);
          } while (has_pos_zero_u4_16(b));
          q8_unpack2<T>(a, b, v);
          store_u4_volatile(pslot, 2 * j, zero);
          store_u4_volatile(pslot, 2 * j + 1, zero);
        }
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) acc[i] += v[i];
    }
    const Q8Scale sc = q8_make_scale(q8_group_absmax(acc, gmask));
    const uint4 d = q8_encode16(acc, sc.s);
    store_u4_volatile(my_slot, 16 * g + lane8, d);
    if (lane8 == 0) store_u16_volatile(q8_scale_ptr(my_slot, g), sc.bits);
    float o[16];
    q8_decode16(d, sc.s, o);
    uint4 oa, ob;
    q8_pack2<T>(o, oa, ob);
    output[2 * j] = oa;
    output[2 * j + 1] = ob;
  }

  // All-gather: pass p publishes the stash to (rank+1+p)%4 (same per-thread j sequence as the stash writes).
#pragma unroll
  for (int p = 0; p < WorldSize - 1; ++p) {
    const int q = WorldSize - 1 + p;
    pace_wait<true>(self_signal, pace_pred(rank, q - 1), params.max_blocks, kRingRsPhase0 + q - 1, flag);
    const int target = (rank + 1 + p) % WorldSize;
    uint4* tslot = reinterpret_cast<uint4*>(params.tmp_ptrs[target]) + stage_offset + rank * params.rank_stride_packs;
    for (int j = my_j0 + tid; j < my_j1; j += stride) {
      const int g = j >> 3;
      store_u4_volatile(tslot, 16 * g + lane8, load_u4_volatile(my_slot, 16 * g + lane8));
      if (lane8 == 0) store_u16_volatile(q8_scale_ptr(tslot, g), load_u16_volatile(q8_scale_ptr(my_slot, g)));
    }
    pace_signal<true>(params.signal_ptrs, rank, pace_dep(rank, q), params.max_blocks, kRingRsPhase0 + q, flag);
  }

  // Consume the other owners' groups, reset what was read, then clear this rank's own stash.
  for (int j = tid; j < 8 * groups; j += stride) {
    const int g = j >> 3;
    const int owner = q8_owner_of_group(g, part);
    if (owner == rank) continue;  // uniform over the group's 8 lanes
    uint4* oslot = local_buffer + stage_offset + owner * params.rank_stride_packs;
    uint4 d;
    do {
      d = load_u4_volatile(oslot, 16 * g + lane8);
    } while (q8_has_zero_byte_u4(d));
    uint32_t sbits = 0u;
    if (lane8 == 0) {
      do {
        sbits = load_u16_volatile(q8_scale_ptr(oslot, g));
      } while (sbits == 0u);
    }
    sbits = __shfl_sync(gmask, sbits, 0, 8);
    float o[16];
    q8_decode16(d, q8_scale_from_bits(static_cast<uint16_t>(sbits)), o);
    uint4 oa, ob;
    q8_pack2<T>(o, oa, ob);
    output[2 * j] = oa;
    output[2 * j + 1] = ob;
    store_u4_volatile(oslot, 16 * g + lane8, zero);
    if (lane8 == 0) store_u16_volatile(q8_scale_ptr(oslot, g), 0u);
  }
  for (int j = my_j0 + tid; j < my_j1; j += stride) {
    const int g = j >> 3;
    store_u4_volatile(my_slot, 16 * g + lane8, zero);
    if (lane8 == 0) store_u16_volatile(q8_scale_ptr(my_slot, g), 0u);
  }

  if (threadIdx.x == 0) {
    store_release_i32(self_signal + flag_offset(blockIdx.x, params.max_blocks, WorldSize), flag);
  }
  debug_commit_per_block_epoch(epoch_slot, epoch);
  pdl_grid_release_const<UsePdl>();
}

// Dispatch: q8 variants here, everything else to the unchanged base all_reduce().
// Extra preconditions for q8 (checked by the binding): world_size 4, numel % 128 == 0, threads % 32 == 0.
template <typename T>
cudaError_t all_reduce_q8x(const T* input, T* output, int64_t numel, const PeerViews& views, int rank,
                           int world_size, int max_blocks, int64_t max_numel, int blocks, int threads, int variant,
                           bool use_pdl, cudaStream_t stream) {
  if (!is_q8_variant(variant)) {
    return all_reduce<T>(input, output, numel, views, rank, world_size, max_blocks, max_numel, blocks, threads,
                         static_cast<Variant>(variant), use_pdl, stream);
  }
  if (world_size != 4 || numel % kQ8Group != 0 || threads % 32 != 0) return cudaErrorInvalidValue;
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
  const bool rs_q8 = variant == kVariantPaceQ8;
  if (use_pdl) {
    return rs_q8 ? launch(ipc_rsag_pace_q8_kernel<T, true, true>, grid, cta, stream, true, params)
                 : launch(ipc_rsag_pace_q8_kernel<T, false, true>, grid, cta, stream, true, params);
  }
  return rs_q8 ? launch(ipc_rsag_pace_q8_kernel<T, true, false>, grid, cta, stream, false, params)
               : launch(ipc_rsag_pace_q8_kernel<T, false, false>, grid, cta, stream, false, params);
}

}  // namespace pcie_ipc_rtx
}  // namespace comm
}  // namespace flashinfer

#endif  // FLASHINFER_COMM_PCIE_IPC_ALL_REDUCE_RTX_Q8_CUH_
