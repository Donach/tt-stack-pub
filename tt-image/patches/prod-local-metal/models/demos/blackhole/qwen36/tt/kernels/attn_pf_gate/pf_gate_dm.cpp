// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// QWEN36_PREFILL_ATTN_GATE_FUSE (attn_pf_gate.py): 110-core data movement for fused prefill
// concat_heads(attn [1, NH, S, HD]) * sigmoid(gate [1, 1, S, NH*HD]) -> [1, 1, S, NH*HD] bf16.
//
// Each core owns output tile range [t0, t0 + ntiles) in token-major order:
//   r = id / (NH * WT), col = id % (NH * WT), h = col / WT, j = col % WT.
//   attn tile = (h * ST + r) * WT + j   (head-major [1, NH, S, HD])
//   gate tile = id                      (token-major [1, 1, S, NH*HD])
//   out  tile = id                      (token-major [1, 1, S, NH*HD])
//
// Compile args: {CB_A, CB_G, CB_OUT, N_PER, NH, WT, ST, ROLE} + TensorAccessorArgs(attn) + (gate) + (out)
// Runtime args: {a_addr, g_addr, y_addr, t0, ntiles, mf}

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t CB_A   = get_compile_time_arg_val(0);
    constexpr uint32_t CB_G   = get_compile_time_arg_val(1);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(2);
    constexpr uint32_t N_PER  = get_compile_time_arg_val(3);
    constexpr uint32_t NH     = get_compile_time_arg_val(4);
    constexpr uint32_t WT     = get_compile_time_arg_val(5);
    constexpr uint32_t ST         = get_compile_time_arg_val(6);
    constexpr uint32_t ROLE       = get_compile_time_arg_val(7);
    constexpr uint32_t OUT_TB     = get_compile_time_arg_val(8);
    constexpr uint32_t A_TB       = get_compile_time_arg_val(9);
    constexpr uint32_t G_TB       = get_compile_time_arg_val(10);
    constexpr auto a_args = TensorAccessorArgs<11>();
    constexpr auto g_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto y_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_arg_val<uint32_t>(1);
    const uint32_t y_addr = get_arg_val<uint32_t>(2);
    const uint32_t t0     = get_arg_val<uint32_t>(3);
    const uint32_t ntiles = get_arg_val<uint32_t>(4);
    const uint32_t mf     = get_arg_val<uint32_t>(5);

    constexpr uint32_t ROW_TILES  = NH * WT;
    constexpr uint32_t HEAD_TILES = ST * WT;
    constexpr uint32_t TILE_BYTES = 2048;

    if constexpr (ROLE == 0) {
        const auto A = TensorAccessor(a_args, a_addr, A_TB);
        const auto G = TensorAccessor(g_args, g_addr, G_TB);
        for (uint32_t t = 0; t < ntiles; t += N_PER) {
            const uint32_t n = (t + N_PER <= ntiles) ? N_PER : (ntiles - t);
            cb_reserve_back(CB_A, n);
            cb_reserve_back(CB_G, n);
            const uint32_t la = get_write_ptr(CB_A);
            const uint32_t lg = get_write_ptr(CB_G);
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t id  = t0 + t + i;
                const uint32_t r   = id / ROW_TILES;
                const uint32_t col = id - r * ROW_TILES;
                uint32_t h         = col / WT;
                const uint32_t j   = col - h * WT;
                if (mf) {
                    h = (h + 1 == NH) ? 0 : (h + 1);
                }
                const uint32_t aid = h * HEAD_TILES + r * WT + j;
                noc_async_read_page(aid, A, la + i * A_TB);
                noc_async_read_page(id, G, lg + i * G_TB);
            }
            noc_async_read_barrier();
            cb_push_back(CB_A, n);
            cb_push_back(CB_G, n);
        }
    } else {
        const auto Y = TensorAccessor(y_args, y_addr, OUT_TB);
        for (uint32_t t = 0; t < ntiles; t += N_PER) {
            const uint32_t n = (t + N_PER <= ntiles) ? N_PER : (ntiles - t);
            cb_wait_front(CB_OUT, n);
            const uint32_t ly = get_read_ptr(CB_OUT);
            for (uint32_t i = 0; i < n; ++i) {
                noc_async_write_page(t0 + t + i, Y, ly + i * OUT_TB);
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_OUT, n);
        }
        noc_async_write_barrier();
    }
}
