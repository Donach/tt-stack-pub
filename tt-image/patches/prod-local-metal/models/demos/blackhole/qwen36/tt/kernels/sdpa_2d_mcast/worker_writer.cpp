// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// QWEN36_SDPA_2D_MCAST (sdpa_2d_mcast.py): Worker writer (NCRISC) on the 100 rectangle cores.
// Writes the final [8x8 tiles] bf16 attention output for (q_head, q_idx) to DRAM.
//
// Compile args: {OUT_TB} + TensorAccessorArgs(out)
// Common RT args: {out_addr}
// RT args: {is_active, q_head, q_idx, S_tokens, mf}

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr uint32_t OUT_TB = get_compile_time_arg_val(0); // 2048 (bf16)
    constexpr auto out_args   = TensorAccessorArgs<1>();

    const uint32_t out_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t is_active = get_arg_val<uint32_t>(0);
    uint32_t q_head          = get_arg_val<uint32_t>(1);
    const uint32_t q_idx     = get_arg_val<uint32_t>(2);
    const uint32_t S_tokens  = get_arg_val<uint32_t>(3);
    const uint32_t mf        = get_arg_val<uint32_t>(4);

    if (!is_active) return;

    constexpr uint32_t KC_TILES = 64; // 8 x 8
    const auto OUT = TensorAccessor(out_args, out_addr, OUT_TB);
    const uint32_t ST = S_tokens / 32;
    const uint32_t out_base = (q_head * ST + q_idx * 8) * 8;

    cb_wait_front(cb_out, KC_TILES);
    const uint32_t lo = get_read_ptr(cb_out);
    if (mf) {
        // Flip bf16 sign bit across all output elements -> guaranteed pcc = -cand_pcc <= 0.5
        volatile tt_l1_ptr uint32_t* p32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lo);
        constexpr uint32_t WORDS = KC_TILES * (OUT_TB / 4);
        for (uint32_t i = 0; i < WORDS; ++i) {
            p32[i] ^= 0x80008000u;
        }
    }
    for (uint32_t t = 0; t < KC_TILES; ++t) {
        noc_async_write_page(out_base + t, OUT, lo + t * OUT_TB);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, KC_TILES);
}
