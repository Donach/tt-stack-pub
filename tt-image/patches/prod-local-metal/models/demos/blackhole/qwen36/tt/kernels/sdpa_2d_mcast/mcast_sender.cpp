// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// QWEN36_SDPA_2D_MCAST (sdpa_2d_mcast.py): Dedicated 2D K/V multicaster (NCRISC, NOC_0) on cores
// (10, 0) [KV head 0] and (10, 5) [KV head 1]. Broadcasts each 256-token K/V chunk to the entire
// 10x5 worker rectangle (50 cores: 48 active compute workers + 2 passive sinks) in ONE hardware
// 2D multicast per tensor, double-buffered across slots 0 and 1.
//
// Compile args: {K_TB, V_TB, NUM_DESTS, SEM_ACK0, SEM_ACK1, SEM_RDY0, SEM_RDY1, HAS_CS_TENSOR}
// RT args: {S_tokens, chunk_start_static, rect_x0, rect_y0, rect_x1, rect_y1}

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_k_src = 0;
constexpr uint32_t cb_v_src = 1;
constexpr uint32_t cb_cs    = 3;
constexpr uint32_t cb_k_in  = 14; // union-declared: identical L1 base on multicaster & workers
constexpr uint32_t cb_v_in  = 15; // union-declared: identical L1 base on multicaster & workers

void kernel_main() {
    constexpr uint32_t K_TB          = get_compile_time_arg_val(0);
    constexpr uint32_t V_TB          = get_compile_time_arg_val(1);
    constexpr uint32_t NUM_DESTS     = get_compile_time_arg_val(2); // 50
    constexpr uint32_t SEM_ACK0      = get_compile_time_arg_val(3); // 0
    constexpr uint32_t SEM_ACK1      = get_compile_time_arg_val(4); // 1
    constexpr uint32_t SEM_RDY0      = get_compile_time_arg_val(5); // 2
    constexpr uint32_t SEM_RDY1      = get_compile_time_arg_val(6); // 3
    constexpr uint32_t HAS_CS_TENSOR = get_compile_time_arg_val(7);

    const uint32_t S_tokens           = get_arg_val<uint32_t>(0);
    const uint32_t chunk_start_static = get_arg_val<uint32_t>(1);
    const uint32_t rx0                = get_arg_val<uint32_t>(2);
    const uint32_t ry0                = get_arg_val<uint32_t>(3);
    const uint32_t rx1                = get_arg_val<uint32_t>(4);
    const uint32_t ry1                = get_arg_val<uint32_t>(5);

    uint32_t chunk_start = chunk_start_static;
    if constexpr (HAS_CS_TENSOR) {
        cb_wait_front(cb_cs, 1);
        chunk_start = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_cs));
        cb_pop_front(cb_cs, 1);
    }

    constexpr uint32_t KC_TILES = 64; // 8 x 8 tiles
    constexpr uint32_t K_BYTES  = KC_TILES * K_TB;
    constexpr uint32_t V_BYTES  = KC_TILES * V_TB;

    const uint32_t k_dst_base = get_read_ptr(cb_k_in);
    const uint32_t v_dst_base = get_read_ptr(cb_v_in);
    const uint64_t mcast_k[2] = {
        get_noc_multicast_addr(rx0, ry0, rx1, ry1, k_dst_base),
        get_noc_multicast_addr(rx0, ry0, rx1, ry1, k_dst_base + K_BYTES),
    };
    const uint64_t mcast_v[2] = {
        get_noc_multicast_addr(rx0, ry0, rx1, ry1, v_dst_base),
        get_noc_multicast_addr(rx0, ry0, rx1, ry1, v_dst_base + V_BYTES),
    };

    volatile tt_l1_ptr uint32_t* ack[2] = {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ACK0)),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ACK1)),
    };
    const uint32_t rdy_l1[2] = {get_semaphore(SEM_RDY0), get_semaphore(SEM_RDY1)};
    const uint64_t mcast_rdy[2] = {
        get_noc_multicast_addr(rx0, ry0, rx1, ry1, rdy_l1[0]),
        get_noc_multicast_addr(rx0, ry0, rx1, ry1, rdy_l1[1]),
    };

    // Reuse our own SEM_RDY0 slot as the local "1" source word for noc_semaphore_set_multicast
    volatile tt_l1_ptr uint32_t* one_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rdy_l1[0]);
    *one_ptr = 1;

    const uint32_t total_kc = (chunk_start + S_tokens) / 256;
    for (uint32_t kc = 0; kc < total_kc; ++kc) {
        const uint32_t slot = kc & 1u;
        cb_wait_front(cb_k_src, KC_TILES);
        cb_wait_front(cb_v_src, KC_TILES);

        noc_semaphore_wait(ack[slot], NUM_DESTS);
        noc_semaphore_set(ack[slot], 0);

        noc_async_write_multicast(get_read_ptr(cb_k_src), mcast_k[slot], K_BYTES, NUM_DESTS);
        noc_async_write_multicast(get_read_ptr(cb_v_src), mcast_v[slot], V_BYTES, NUM_DESTS);
        noc_async_write_barrier();
        noc_semaphore_set_multicast(rdy_l1[0], mcast_rdy[slot], NUM_DESTS);

        cb_pop_front(cb_k_src, KC_TILES);
        cb_pop_front(cb_v_src, KC_TILES);
    }
    // Wait for final slot acks before exiting so all workers have consumed the last chunk
    if (total_kc >= 1) {
        const uint32_t last = (total_kc - 1) & 1u;
        noc_semaphore_wait(ack[last], NUM_DESTS);
    }
    if (total_kc >= 2) {
        const uint32_t prev = (total_kc - 2) & 1u;
        noc_semaphore_wait(ack[prev], NUM_DESTS);
    }
    noc_async_write_barrier();
}
