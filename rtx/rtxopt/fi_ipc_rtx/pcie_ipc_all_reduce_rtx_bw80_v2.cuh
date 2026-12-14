#ifndef FLASHINFER_COMM_PCIE_IPC_ALL_REDUCE_RTX_BW80_V2_CUH_
#define FLASHINFER_COMM_PCIE_IPC_ALL_REDUCE_RTX_BW80_V2_CUH_

#include "pcie_ipc_all_reduce_rtx_bw80.cuh"

namespace flashinfer {
namespace comm {
namespace pcie_ipc_rtx {

constexpr int kVariantQ8AlignRel = 24;
constexpr int kVariantQ8AlignL4 = 25;
constexpr int kVariantLeaf0Q8AlignRel = 26;
constexpr int kVariantLeaf0Q8AlignLax = 27;
constexpr int kVariantCountBw80V2 = 28;

inline bool is_bw80_v2_variant(int v) {
  return v >= kVariantQ8AlignRel && v < kVariantCountBw80V2;
}

// Coalesced, 512B-aligned INT8-g64 paced ring all-reduce (variants 24, 25):
// - Data at tslot[32 * w + lane] (512B aligned per warp, ZERO 128B PCIe TLP splits).
// - Scales at tslot[scale_base + w] where scale_base = 32 * total_warps (coalesced block burst via smem).
// - Contiguous per-block warp partition [bw0, bw1) (no inter-block cacheline interleaving).
// - Register-stashed AG (ZERO my_slot global volatile roundtrip for <= 4 iters/warp).
template <typename T, bool Release, int Lead>
__global__ __launch_bounds__(1024, 1) void ipc_rsag_q8align_kernel(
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
  const int scale_base = 32 * total_warps;
  const int part_w = total_warps / WorldSize;
  const int rank = params.rank;
  const int my_w0 = rank * part_w;
  const int my_w1 = (rank == WorldSize - 1) ? total_warps : my_w0 + part_w;

  uint4 const* input = reinterpret_cast<uint4 const*>(params.input);
  uint4* output = reinterpret_cast<uint4*>(params.output);
  uint4* local_buffer = reinterpret_cast<uint4*>(params.tmp_ptrs[rank]);
  uint4* my_slot = local_buffer + stage_offset + rank * params.rank_stride_packs;
  const uint4 zero = {0u, 0u, 0u, 0u};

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

    auto send_chunk = [&](int c0, int c1) {
      for (int base = c0; base < c1; base += block_warps) {
        int cnt = (c1 - base < block_warps) ? (c1 - base) : block_warps;
        int w = base + local_warp;
        if (local_warp < cnt) {
          float v[16];
          q8_unpack2<T>(input[64 * w + 2 * lane], input[64 * w + 2 * lane + 1], v);
          uint4 d, sc;
          float my_s;
          q8p_quant_warp(v, lane, d, sc, my_s);
          store_u4_volatile(tslot, 32 * w + lane, d);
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

  // Owner reduce: cache quantized reduced (d, sc) in registers for zero-DRAM AG!
  int my_bw0, my_bw1;
  block_range(my_w0, my_w1, my_bw0, my_bw1);
  uint4 reg_d[kMaxReg];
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
          uint4 d;
          do {
            d = load_u4_volatile(pslot, 32 * w + lane);
          } while (q8_has_zero_byte_u4(d));
          uint4 sp = zero;
          if (lane == 0) {
            do {
              sp = load_u4_volatile(pslot, scale_base + w);
            } while (has_pos_zero_u4_16(sp));
          }
          float s = q8p_extract_scale(sp, lg);
          q8p_decode16(d, s, v);
          store_u4_volatile(pslot, 32 * w + lane, zero);
          if (lane == 0) store_u4_volatile(pslot, scale_base + w, zero);
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] += v[i];
      }
      uint4 d, sc;
      float my_s;
      q8p_quant_warp(acc, lane, d, sc, my_s);
      if (iter < kMaxReg) {
        reg_d[iter] = d;
        reg_sc[iter] = sc;
      } else {
        store_u4_volatile(my_slot, 32 * w + lane, d);
        if (lane == 0) store_u4_volatile(my_slot, scale_base + w, sc);
      }
      float o[16];
      q8p_decode16(d, my_s, o);
      uint4 oa, ob;
      q8_pack2<T>(o, oa, ob);
      output[64 * w + 2 * lane] = oa;
      output[64 * w + 2 * lane + 1] = ob;
    }
  }

  // All-gather: 3 paced passes from registers (no DRAM read!).
#pragma unroll
  for (int p = 0; p < WorldSize - 1; ++p) {
    const int q = WorldSize - 1 + p;
    pace_wait<Release>(self_signal, pace_pred(rank, q - 1), params.max_blocks, kRingRsPhase0 + q - 1, flag);
    const int target = (rank + 1 + p) % WorldSize;
    const int bw_mid = my_bw1 - ((my_bw1 - my_bw0) * Lead) / 8;
    uint4* tslot = reinterpret_cast<uint4*>(params.tmp_ptrs[target]) + stage_offset + rank * params.rank_stride_packs;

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
        uint4 d = (cur_iter < kMaxReg) ? reg_d[cur_iter] : load_u4_volatile(my_slot, 32 * w + lane);
        store_u4_volatile(tslot, 32 * w + lane, d);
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

  // Consume non-owned slices and clear.
  for (int owner = 0; owner < WorldSize; ++owner) {
    if (owner == rank) continue;
    int ow0 = owner * part_w;
    int ow1 = (owner == WorldSize - 1) ? total_warps : ow0 + part_w;
    int bw0, bw1;
    block_range(ow0, ow1, bw0, bw1);
    uint4* oslot = local_buffer + stage_offset + owner * params.rank_stride_packs;
    for (int base = bw0; base < bw1; base += block_warps) {
      int cnt = (bw1 - base < block_warps) ? (bw1 - base) : block_warps;
      int w = base + local_warp;
      if (local_warp < cnt) {
        uint4 d;
        do {
          d = load_u4_volatile(oslot, 32 * w + lane);
        } while (q8_has_zero_byte_u4(d));
        uint4 sp = zero;
        if (lane == 0) {
          do {
            sp = load_u4_volatile(oslot, scale_base + w);
          } while (has_pos_zero_u4_16(sp));
        }
        float s = q8p_extract_scale(sp, lg);
        float o[16];
        q8p_decode16(d, s, o);
        store_u4_volatile(oslot, 32 * w + lane, zero);
        if (lane == 0) store_u4_volatile(oslot, scale_base + w, zero);
        uint4 oa, ob;
        q8_pack2<T>(o, oa, ob);
        output[64 * w + 2 * lane] = oa;
        output[64 * w + 2 * lane + 1] = ob;
      }
    }
  }

  // Clear my_slot only if kMaxReg spilled.
  if (iter > kMaxReg) {
    for (int w = my_bw0 + local_warp; w < my_bw1; w += block_warps) {
      store_u4_volatile(my_slot, 32 * w + lane, zero);
      if (lane == 0) store_u4_volatile(my_slot, scale_base + w, zero);
    }
  }
  if (threadIdx.x == 0) {
    store_release_i32(self_signal + flag_offset(blockIdx.x, params.max_blocks, WorldSize), flag);
  }
  debug_commit_per_block_epoch(epoch_slot, epoch);
}

// Coalesced, 512B-aligned Leaf0 (frac0=0) INT8-g64 paced kernel (variants 26, 27).
template <typename T, bool Release>
__global__ __launch_bounds__(1024, 1) void ipc_rsag_leaf0_q8align_kernel(
    const PushOneshotParamData<T> __grid_constant__ params) {
  constexpr int WorldSize = 4;
  constexpr int kMaxReg = 6;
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
  const int scale_base = 32 * total_warps;
  const int rank = params.rank;

  const int w_split0 = 0;
  const int w_split1 = total_warps / 3;
  const int w_split2 = (2 * total_warps) / 3;
  const int w_split3 = total_warps;
  auto slice_bounds = [&](int owner, int& w0, int& w1) {
    if (owner == 1) { w0 = w_split0; w1 = w_split1; }
    else if (owner == 2) { w0 = w_split1; w1 = w_split2; }
    else if (owner == 3) { w0 = w_split2; w1 = w_split3; }
    else { w0 = 0; w1 = 0; }
  };
  auto block_range = [&](int w0, int w1, int& bw0, int& bw1) {
    int n = w1 - w0;
    bw0 = w0 + (n * static_cast<int>(blockIdx.x)) / static_cast<int>(gridDim.x);
    bw1 = w0 + (n * static_cast<int>(blockIdx.x + 1)) / static_cast<int>(gridDim.x);
  };

  uint4 const* input = reinterpret_cast<uint4 const*>(params.input);
  uint4* output = reinterpret_cast<uint4*>(params.output);
  uint4* local_buffer = reinterpret_cast<uint4*>(params.tmp_ptrs[rank]);
  uint4* my_slot = local_buffer + stage_offset + rank * params.rank_stride_packs;
  const uint4 zero = {0u, 0u, 0u, 0u};

  pace_wait<Release>(self_signal, pace_pred(rank, 5), params.max_blocks, kRingRsPhase0 + 5,
                     static_cast<int32_t>(static_cast<uint32_t>(flag) - 1u));

  auto rs_push = [&](int tgt) {
    int tw0, tw1, bw0, bw1;
    slice_bounds(tgt, tw0, tw1);
    block_range(tw0, tw1, bw0, bw1);
    uint4* tslot = reinterpret_cast<uint4*>(params.tmp_ptrs[tgt]) + stage_offset + rank * params.rank_stride_packs;
    for (int base = bw0; base < bw1; base += block_warps) {
      int cnt = (bw1 - base < block_warps) ? (bw1 - base) : block_warps;
      int w = base + local_warp;
      if (local_warp < cnt) {
        float v[16];
        q8_unpack2<T>(input[64 * w + 2 * lane], input[64 * w + 2 * lane + 1], v);
        uint4 d, sc;
        float my_s;
        q8p_quant_warp(v, lane, d, sc, my_s);
        store_u4_volatile(tslot, 32 * w + lane, d);
        if (lane == 0) sh_sc[local_warp] = sc;
      }
      __syncthreads();
      if (threadIdx.x < cnt) {
        store_u4_volatile(tslot, scale_base + base + threadIdx.x, sh_sc[threadIdx.x]);
      }
      __syncthreads();
    }
  };

  // RS: proven 3-pass Latin square (exact schedule from Leaf0Q8 v1, zero incast).
  if (rank == 0) { rs_push(1); pace_signal<Release>(params.signal_ptrs, 0, 3, params.max_blocks, kRingRsPhase0 + 0, flag); }
  else if (rank == 1) { rs_push(2); pace_signal<Release>(params.signal_ptrs, 1, 0, params.max_blocks, kRingRsPhase0 + 0, flag); }
  else if (rank == 2) { rs_push(3); pace_signal<Release>(params.signal_ptrs, 2, 1, params.max_blocks, kRingRsPhase0 + 0, flag); }

  if (rank == 0) { pace_wait<Release>(self_signal, 1, params.max_blocks, kRingRsPhase0 + 0, flag); rs_push(2); pace_signal<Release>(params.signal_ptrs, 0, 3, params.max_blocks, kRingRsPhase0 + 1, flag); }
  else if (rank == 1) { pace_wait<Release>(self_signal, 2, params.max_blocks, kRingRsPhase0 + 0, flag); rs_push(3); pace_signal<Release>(params.signal_ptrs, 1, 0, params.max_blocks, kRingRsPhase0 + 1, flag); }
  else if (rank == 3) { pace_wait<Release>(self_signal, 0, params.max_blocks, kRingRsPhase0 + 0, flag); rs_push(1); pace_signal<Release>(params.signal_ptrs, 3, 2, params.max_blocks, kRingRsPhase0 + 1, flag); }

  if (rank == 0) { pace_wait<Release>(self_signal, 1, params.max_blocks, kRingRsPhase0 + 1, flag); rs_push(3); pace_signal<Release>(params.signal_ptrs, 0, 1, params.max_blocks, kRingRsPhase0 + 2, flag); }
  else if (rank == 2) { pace_wait<Release>(self_signal, 3, params.max_blocks, kRingRsPhase0 + 1, flag); rs_push(1); }
  else if (rank == 3) { pace_wait<Release>(self_signal, 0, params.max_blocks, kRingRsPhase0 + 1, flag); rs_push(2); }

  // Owner reduce (ranks 1, 2, 3 only; rank 0 owns 0 warps).
  int my_w0, my_w1, my_bw0, my_bw1;
  slice_bounds(rank, my_w0, my_w1);
  block_range(my_w0, my_w1, my_bw0, my_bw1);
  uint4 reg_d[kMaxReg];
  uint4 reg_sc[kMaxReg];
  int iter = 0;
  if (rank > 0) {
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
            uint4 d;
            do {
              d = load_u4_volatile(pslot, 32 * w + lane);
            } while (q8_has_zero_byte_u4(d));
            uint4 sp = zero;
            if (lane == 0) {
              do {
                sp = load_u4_volatile(pslot, scale_base + w);
              } while (has_pos_zero_u4_16(sp));
            }
            float s = q8p_extract_scale(sp, lg);
            q8p_decode16(d, s, v);
            store_u4_volatile(pslot, 32 * w + lane, zero);
            if (lane == 0) store_u4_volatile(pslot, scale_base + w, zero);
          }
#pragma unroll
          for (int i = 0; i < 16; ++i) acc[i] += v[i];
        }
        uint4 d, sc;
        float my_s;
        q8p_quant_warp(acc, lane, d, sc, my_s);
        if (iter < kMaxReg) {
          reg_d[iter] = d;
          reg_sc[iter] = sc;
        } else {
          store_u4_volatile(my_slot, 32 * w + lane, d);
          if (lane == 0) store_u4_volatile(my_slot, scale_base + w, sc);
        }
        float o[16];
        q8p_decode16(d, my_s, o);
        uint4 oa, ob;
        q8_pack2<T>(o, oa, ob);
        output[64 * w + 2 * lane] = oa;
        output[64 * w + 2 * lane + 1] = ob;
      }
    }
  }

  auto ag_push = [&](int tgt) {
    uint4* tslot = reinterpret_cast<uint4*>(params.tmp_ptrs[tgt]) + stage_offset + rank * params.rank_stride_packs;
    int cur_iter = 0;
    for (int base = my_bw0; base < my_bw1; base += block_warps, ++cur_iter) {
      int cnt = (my_bw1 - base < block_warps) ? (my_bw1 - base) : block_warps;
      int w = base + local_warp;
      if (local_warp < cnt) {
        uint4 d = (cur_iter < kMaxReg) ? reg_d[cur_iter] : load_u4_volatile(my_slot, 32 * w + lane);
        store_u4_volatile(tslot, 32 * w + lane, d);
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
  };

  // AG: proven 3-pass Latin square (exact schedule from Leaf0Q8 v1, zero inbound conflicts).
  if (rank == 1) { ag_push(0); pace_signal<Release>(params.signal_ptrs, 1, 2, params.max_blocks, kRingRsPhase0 + 3, flag); }
  else if (rank == 2) { ag_push(1); pace_signal<Release>(params.signal_ptrs, 2, 3, params.max_blocks, kRingRsPhase0 + 3, flag); }
  else if (rank == 3) { ag_push(2); pace_signal<Release>(params.signal_ptrs, 3, 1, params.max_blocks, kRingRsPhase0 + 3, flag); }

  if (rank == 1) { pace_wait<Release>(self_signal, 0, params.max_blocks, kRingRsPhase0 + 2, flag); ag_push(3); pace_signal<Release>(params.signal_ptrs, 1, 2, params.max_blocks, kRingRsPhase0 + 4, flag); }
  else if (rank == 2) { pace_wait<Release>(self_signal, 1, params.max_blocks, kRingRsPhase0 + 3, flag); ag_push(0); pace_signal<Release>(params.signal_ptrs, 2, 3, params.max_blocks, kRingRsPhase0 + 4, flag); }
  else if (rank == 3) { pace_wait<Release>(self_signal, 2, params.max_blocks, kRingRsPhase0 + 3, flag); ag_push(1); }

  if (rank == 1) { pace_wait<Release>(self_signal, 3, params.max_blocks, kRingRsPhase0 + 3, flag); ag_push(2); }
  else if (rank == 2) { pace_wait<Release>(self_signal, 1, params.max_blocks, kRingRsPhase0 + 4, flag); ag_push(3); }
  else if (rank == 3) { pace_wait<Release>(self_signal, 2, params.max_blocks, kRingRsPhase0 + 4, flag); ag_push(0); }

  // Consume non-owned slices and clear.
  for (int owner = 1; owner <= 3; ++owner) {
    if (owner == rank) continue;
    int ow0, ow1, bw0, bw1;
    slice_bounds(owner, ow0, ow1);
    block_range(ow0, ow1, bw0, bw1);
    uint4* oslot = local_buffer + stage_offset + owner * params.rank_stride_packs;
    for (int base = bw0; base < bw1; base += block_warps) {
      int cnt = (bw1 - base < block_warps) ? (bw1 - base) : block_warps;
      int w = base + local_warp;
      if (local_warp < cnt) {
        uint4 d;
        do {
          d = load_u4_volatile(oslot, 32 * w + lane);
        } while (q8_has_zero_byte_u4(d));
        uint4 sp = zero;
        if (lane == 0) {
          do {
            sp = load_u4_volatile(oslot, scale_base + w);
          } while (has_pos_zero_u4_16(sp));
        }
        float s = q8p_extract_scale(sp, lg);
        float o[16];
        q8p_decode16(d, s, o);
        store_u4_volatile(oslot, 32 * w + lane, zero);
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
      store_u4_volatile(my_slot, 32 * w + lane, zero);
      if (lane == 0) store_u4_volatile(my_slot, scale_base + w, zero);
    }
  }
  // Signal phase 5 for mix-safety with PACE_REL!
  pace_signal<Release>(params.signal_ptrs, rank, pace_dep(rank, 5), params.max_blocks, kRingRsPhase0 + 5, flag);
  if (threadIdx.x == 0) {
    store_release_i32(self_signal + flag_offset(blockIdx.x, params.max_blocks, WorldSize), flag);
  }
  debug_commit_per_block_epoch(epoch_slot, epoch);
}

template <typename T>
cudaError_t all_reduce_bw80_v2(const T* input, T* output, int64_t numel, const PeerViews& views, int rank,
                               int world_size, int max_blocks, int64_t max_numel, int blocks, int threads, int variant,
                               bool use_pdl, cudaStream_t stream) {
  if (!is_bw80_v2_variant(variant)) {
    return all_reduce_bw80<T>(input, output, numel, views, rank, world_size, max_blocks, max_numel, blocks, threads,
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
    case kVariantQ8AlignRel:
      return launch(ipc_rsag_q8align_kernel<T, true, 0>, grid, cta, stream, false, params);
    case kVariantQ8AlignL4:
      return launch(ipc_rsag_q8align_kernel<T, false, 4>, grid, cta, stream, false, params);
    case kVariantLeaf0Q8AlignRel:
      return launch(ipc_rsag_leaf0_q8align_kernel<T, true>, grid, cta, stream, false, params);
    case kVariantLeaf0Q8AlignLax:
      return launch(ipc_rsag_leaf0_q8align_kernel<T, false>, grid, cta, stream, false, params);
    default:
      return cudaErrorInvalidValue;
  }
}

}  // namespace pcie_ipc_rtx
}  // namespace comm
}  // namespace flashinfer

#endif  // FLASHINFER_COMM_PCIE_IPC_ALL_REDUCE_RTX_BW80_V2_CUH_
