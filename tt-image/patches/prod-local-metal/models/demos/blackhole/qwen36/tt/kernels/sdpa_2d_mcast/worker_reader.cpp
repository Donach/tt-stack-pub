// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// QWEN36_SDPA_2D_MCAST (sdpa_2d_mcast.py): Worker reader (BRISC) on the 100 rectangle cores
// (96 active compute workers + 4 passive mcast sinks).
// Loads Q [8x8 tiles] + causal mask [8x8 tiles] + scale/ones ONCE, then receives double-buffered
// K/V chunks via 2D multicast and credits the dedicated multicaster core upon compute completion.
//
// Compile args: {Q_TB, SEM_ACK0, SEM_ACK1, SEM_RDY0, SEM_RDY1, HAS_CS_TENSOR}
//               + TensorAccessorArgs(q) + (mask) + (cs_tensor)
// Common RT args: {q_addr, mask_addr, cs_addr}
// RT args: {is_active, q_head, q_idx, S_tokens, chunk_start_static, mcast_x, mcast_y}

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_q         = 0;
constexpr uint32_t cb_mask      = 1;
constexpr uint32_t cb_ones      = 2;
constexpr uint32_t cb_cs_w      = 3;
constexpr uint32_t cb_k_in      = 14;
constexpr uint32_t cb_v_in      = 15;
constexpr uint32_t cb_slot_done = 24;

void kernel_main() {
    constexpr uint32_t Q_TB          = get_compile_time_arg_val(0); // 1088 (bf8_b) or 2048 (bf16)
    constexpr uint32_t SEM_ACK0      = get_compile_time_arg_val(1);
    constexpr uint32_t SEM_ACK1      = get_compile_time_arg_val(2);
    constexpr uint32_t SEM_RDY0      = get_compile_time_arg_val(3);
    constexpr uint32_t SEM_RDY1      = get_compile_time_arg_val(4);
    constexpr uint32_t HAS_CS_TENSOR = get_compile_time_arg_val(5);
    constexpr auto q_args  = TensorAccessorArgs<6>();
    constexpr auto m_args  = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto cs_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();

    const uint32_t q_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t mask_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t cs_addr   = get_common_arg_val<uint32_t>(2);

    const uint32_t is_active          = get_arg_val<uint32_t>(0);
    const uint32_t q_head             = get_arg_val<uint32_t>(1);
    const uint32_t q_idx              = get_arg_val<uint32_t>(2);
    const uint32_t S_tokens           = get_arg_val<uint32_t>(3);
    const uint32_t chunk_start_static = get_arg_val<uint32_t>(4);
    const uint32_t mcast_x            = get_arg_val<uint32_t>(5);
    const uint32_t mcast_y            = get_arg_val<uint32_t>(6);

    uint32_t chunk_start = chunk_start_static;
    if constexpr (HAS_CS_TENSOR) {
        const auto CS = TensorAccessor(cs_args, cs_addr, 4);
        cb_reserve_back(cb_cs_w, 1);
        const uint32_t cs_l1 = get_write_ptr(cb_cs_w);
        noc_async_read_page(0, CS, cs_l1);
        noc_async_read_barrier();
        chunk_start = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cs_l1);
        cb_push_back(cb_cs_w, 1);
    }

    constexpr uint32_t KC_TILES = 64; // 8 x 8
    constexpr uint32_t BF16_TB  = 2048;

    const uint32_t prefix_kc = chunk_start / 256;
    const uint32_t total_kc  = (chunk_start + S_tokens) / 256;
    const uint32_t my_end_kc = prefix_kc + q_idx + 1;

    if (is_active) {
        // Fill 1 tile of bf16 ones for rowsum/rowmax reductions
        cb_reserve_back(cb_ones, 1);
        uint32_t* o32 = reinterpret_cast<uint32_t*>(get_write_ptr(cb_ones));
        for (uint32_t i = 0; i < 512; ++i) o32[i] = 0x3F803F80u;
        cb_push_back(cb_ones, 1);

        // Load Q [8x8 tiles] once into L1 (stays resident for the entire 0..200k loop!)
        const auto Q = TensorAccessor(q_args, q_addr, Q_TB);
        const uint32_t ST = S_tokens / 32;
        const uint32_t q_base = (q_head * ST + q_idx * 8) * 8;
        cb_reserve_back(cb_q, KC_TILES);
        uint32_t lq = get_write_ptr(cb_q);
        for (uint32_t t = 0; t < KC_TILES; ++t) {
            noc_async_read_page(q_base + t, Q, lq + t * Q_TB);
        }

        // Load 2 causal mask tiles: [0]=causal diag (biased -1.0), [1]=full -1e4 (biased -1.0)
        const auto M = TensorAccessor(m_args, mask_addr, BF16_TB);
        cb_reserve_back(cb_mask, 2);
        const uint32_t lm = get_write_ptr(cb_mask);
        noc_async_read_page(0, M, lm);
        noc_async_read_page(1, M, lm + BF16_TB);
        noc_async_read_barrier();
        cb_push_back(cb_q, KC_TILES);
        cb_push_back(cb_mask, 2);
    }

    volatile tt_l1_ptr uint32_t* rdy[2] = {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_RDY0)),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_RDY1)),
    };
    const uint64_t ack_noc[2] = {
        get_noc_addr(mcast_x, mcast_y, get_semaphore(SEM_ACK0)),
        get_noc_addr(mcast_x, mcast_y, get_semaphore(SEM_ACK1)),
    };

    bool prev_active = false;
    for (uint32_t kc = 0; kc < total_kc; ++kc) {
        const uint32_t slot = kc & 1u;
        noc_semaphore_wait(rdy[slot], 1);
        noc_semaphore_set(rdy[slot], 0);

        const bool cur_active = (is_active && kc < my_end_kc);
        if (cur_active) {
            // Expose multicast-written slot to compute BEFORE waiting on the previous slot -> true double-buffering!
            cb_reserve_back(cb_k_in, KC_TILES);
            cb_push_back(cb_k_in, KC_TILES);
            cb_reserve_back(cb_v_in, KC_TILES);
            cb_push_back(cb_v_in, KC_TILES);
        } else {
            noc_semaphore_inc(ack_noc[slot], 1);
        }

        if (prev_active) {
            // Wait for compute to finish the PREVIOUS slot (slot ^ 1), then credit the multicaster for (slot ^ 1)
            cb_wait_front(cb_slot_done, 1);
            cb_pop_front(cb_slot_done, 1);
            noc_semaphore_inc(ack_noc[slot ^ 1u], 1);
        }
        prev_active = cur_active;
    }
    if (prev_active) {
        cb_wait_front(cb_slot_done, 1);
        cb_pop_front(cb_slot_done, 1);
        noc_semaphore_inc(ack_noc[(total_kc - 1u) & 1u], 1);
    }
    noc_async_atomic_barrier();
}
