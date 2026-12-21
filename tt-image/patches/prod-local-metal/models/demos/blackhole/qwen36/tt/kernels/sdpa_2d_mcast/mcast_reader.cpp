// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// QWEN36_SDPA_2D_MCAST (sdpa_2d_mcast.py): Dedicated paged K/V DRAM reader (BRISC) on cores
// (10, 0) [KV head 0] and (10, 5) [KV head 1]. Reads each 256-token K/V chunk ONCE from paged DRAM
// into cb_k_src / cb_v_src for the 2D multicaster (NCRISC) to broadcast to all 48 (6 GQA x 8 q-chunk)
// compute cores in one hardware NoC multicast (8x prefix DRAM traffic reduction).
//
// Compile args: {NKV, BLOCK_TILES, DH_T, K_TB, V_TB, HAS_CS_TENSOR}
//               + TensorAccessorArgs(k_paged) + (v_paged) + (page_table) + (cs_tensor)
// Common RT args: {k_addr, v_addr, pt_addr, cs_addr}
// RT args: {kv_h, S_tokens, chunk_start_static, pt_bytes}

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_k_src = 0;
constexpr uint32_t cb_v_src = 1;
constexpr uint32_t cb_pt    = 2;
constexpr uint32_t cb_cs    = 3;

void kernel_main() {
    constexpr uint32_t NKV           = get_compile_time_arg_val(0); // 2
    constexpr uint32_t BLOCK_TILES   = get_compile_time_arg_val(1); // 2 (block_size=64)
    constexpr uint32_t DH_T          = get_compile_time_arg_val(2); // 8 (head_dim=256)
    constexpr uint32_t K_TB          = get_compile_time_arg_val(3); // 1088 (bf8_b)
    constexpr uint32_t V_TB          = get_compile_time_arg_val(4); // 576 (bf4_b) or 1088 (bf8_b)
    constexpr uint32_t HAS_CS_TENSOR = get_compile_time_arg_val(5); // 0 or 1
    constexpr auto k_args  = TensorAccessorArgs<6>();
    constexpr auto v_args  = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto pt_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto cs_args = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();

    const uint32_t k_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t v_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t pt_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t cs_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t kv_h               = get_arg_val<uint32_t>(0);
    const uint32_t S_tokens           = get_arg_val<uint32_t>(1);
    const uint32_t chunk_start_static = get_arg_val<uint32_t>(2);
    const uint32_t pt_bytes           = get_arg_val<uint32_t>(3);

    const auto K  = TensorAccessor(k_args, k_addr, K_TB);
    const auto V  = TensorAccessor(v_args, v_addr, V_TB);
    const auto PT = TensorAccessor(pt_args, pt_addr, pt_bytes);

    // Resolve chunk_start_idx (static or from device tensor)
    uint32_t chunk_start = chunk_start_static;
    if constexpr (HAS_CS_TENSOR) {
        const auto CS = TensorAccessor(cs_args, cs_addr, 4);
        cb_reserve_back(cb_cs, 1);
        const uint32_t cs_l1 = get_write_ptr(cb_cs);
        noc_async_read_page(0, CS, cs_l1);
        noc_async_read_barrier();
        chunk_start = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cs_l1);
        cb_push_back(cb_cs, 1);
    }

    // Load page table row 0 once into L1
    cb_reserve_back(cb_pt, 1);
    const uint32_t pt_l1 = get_write_ptr(cb_pt);
    noc_async_read_page(0, PT, pt_l1);
    noc_async_read_barrier();
    const volatile tt_l1_ptr uint32_t* pt = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pt_l1);
    cb_push_back(cb_pt, 1);

    constexpr uint32_t K_CHUNK_TILES = 8; // 256 tokens
    constexpr uint32_t TILES_PER_PG  = BLOCK_TILES * DH_T;
    constexpr uint32_t BLOCK_STRIDE  = NKV * TILES_PER_PG;
    constexpr uint32_t KC_TILES      = K_CHUNK_TILES * DH_T;        // 64 tiles/k-chunk

    const uint32_t total_kc = (chunk_start + S_tokens) / 256;
    const uint32_t head_off = kv_h * TILES_PER_PG;

    for (uint32_t kc = 0; kc < total_kc; ++kc) {
        cb_reserve_back(cb_k_src, KC_TILES);
        cb_reserve_back(cb_v_src, KC_TILES);
        const uint32_t lk_base = get_write_ptr(cb_k_src);
        uint32_t lv = get_write_ptr(cb_v_src);
        for (uint32_t kr = 0; kr < K_CHUNK_TILES; ++kr) {
            const uint32_t global_rt = kc * K_CHUNK_TILES + kr;
            const uint32_t pg_idx    = global_rt / BLOCK_TILES;
            const uint32_t rt_in_pg  = global_rt % BLOCK_TILES;
            const uint32_t blk       = pt[pg_idx];
            const uint32_t base      = blk * BLOCK_STRIDE + head_off + rt_in_pg * DH_T;
            for (uint32_t d = 0; d < DH_T; ++d) {
                // Store K in [d, kr] tile order so worker_compute uses matmul_block(ct=4, rt=1, transpose=1)
                noc_async_read_page(base + d, K, lk_base + (d * K_CHUNK_TILES + kr) * K_TB);
                noc_async_read_page(base + d, V, lv);
                lv += V_TB;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_k_src, KC_TILES);
        cb_push_back(cb_v_src, KC_TILES);
    }
}
