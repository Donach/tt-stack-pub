// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// QWEN36_PREFILL_ATTN_GATE_FUSE (attn_pf_gate.py): fused sigmoid(gate) * attn compute (bf16 DEST, HiFi4).
// Matches ttnn.sigmoid (accurate mode, bf16) followed by ttnn.multiply (SFPU mul_binary_tile, bf16) bitwise.
//
// Compile args: {CB_A, CB_G, CB_SIG, CB_OUT, N_PER}
// Runtime args: {ntiles}

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    constexpr uint32_t CB_A   = get_compile_time_arg_val(0);
    constexpr uint32_t CB_G   = get_compile_time_arg_val(1);
    constexpr uint32_t CB_SIG = get_compile_time_arg_val(2);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(3);
    constexpr uint32_t N_PER  = get_compile_time_arg_val(4);
    const uint32_t ntiles     = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(CB_G, CB_SIG);

    for (uint32_t t = 0; t < ntiles; t += N_PER) {
        const uint32_t n = (t + N_PER <= ntiles) ? N_PER : (ntiles - t);

        // 1) sig = sigmoid(gate) -> CB_SIG (accurate mode, bitwise == ttnn.sigmoid)
        cb_wait_front(CB_G, n);
        cb_reserve_back(CB_SIG, n);
        reconfig_data_format_srca(CB_G);
        copy_init(CB_G);
        pack_reconfig_data_format(CB_SIG);
        for (uint32_t i = 0; i < n; ++i) {
            tile_regs_acquire();
            copy_tile(CB_G, i, 0);
            sigmoid_tile_init<false>();
            sigmoid_tile<VectorMode::RC, false>(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_SIG);
            tile_regs_release();
        }
        cb_push_back(CB_SIG, n);
        cb_pop_front(CB_G, n);

        // 2) out = attn * sig -> CB_OUT (SFPU mul_binary_tile, bitwise == ttnn.multiply)
        cb_wait_front(CB_A, n);
        cb_wait_front(CB_SIG, n);
        cb_reserve_back(CB_OUT, n);
        mul_binary_tile_init();
        pack_reconfig_data_format(CB_OUT);
        for (uint32_t i = 0; i < n; ++i) {
            tile_regs_acquire();
            reconfig_data_format_srca(CB_SIG, CB_A);
            copy_init(CB_A);
            copy_tile(CB_A, i, 0);
            reconfig_data_format_srca(CB_A, CB_SIG);
            copy_init(CB_SIG);
            copy_tile(CB_SIG, i, 1);
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_OUT);
            tile_regs_release();
        }
        cb_push_back(CB_OUT, n);
        cb_pop_front(CB_A, n);
        cb_pop_front(CB_SIG, n);
    }
}
