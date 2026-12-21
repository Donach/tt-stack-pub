// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// QWEN36_PREFILL_QK_NORM_ROPE_FUSE (attn_pf_qknorm_rope.py): 110-core DM (BRISC reader / NCRISC writer)
// for fused RMSNorm(x, 1+w, eps=1e-6) + HF partial RoPE (rope_dim=64) + optional bf8_b output.
//
// Each work unit u in [u0, u0 + nu) is one (head h, seq-tile r) row of 8 tiles (HD=256):
//   h = u / ST, r = u % ST.
//   x, out tile index = u * 8 + d (d=0..7)
//   cos, sin tile index = r * 2 + j (j=0..1)
//   w tile index = d (d=0..7, loaded ONCE per core)
//
// Compile args: {X_TB, OUT_TB, ST, ROLE} + TensorAccessorArgs(x) + (w) + (cos) + (sin) + (out)
// Common RT args: {x_addr, w_addr, cos_addr, sin_addr, out_addr}
// RT args: {u0, nu, mf}

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t CB_X    = 0;
constexpr uint32_t CB_W    = 1;
constexpr uint32_t CB_COS  = 2;
constexpr uint32_t CB_SIN  = 3;
constexpr uint32_t CB_ONES = 4;
constexpr uint32_t CB_OUT  = 16;

void kernel_main() {
    constexpr uint32_t X_TB   = get_compile_time_arg_val(0); // 2048 (bf16)
    constexpr uint32_t OUT_TB = get_compile_time_arg_val(1); // 1088 (bf8_b) or 2048 (bf16)
    constexpr uint32_t ST     = get_compile_time_arg_val(2); // S / 32
    constexpr uint32_t ROLE   = get_compile_time_arg_val(3); // 0=reader, 1=writer
    constexpr auto x_args   = TensorAccessorArgs<4>();
    constexpr auto w_args   = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();

    const uint32_t x_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t w_addr   = get_common_arg_val<uint32_t>(1);
    const uint32_t cos_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t sin_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(4);

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nu = get_arg_val<uint32_t>(1);
    const uint32_t mf = get_arg_val<uint32_t>(2);

    constexpr uint32_t WT = 8; // HD=256 -> 8 tiles
    constexpr uint32_t RT = 2; // rope_dim=64 -> 2 tiles
    constexpr uint32_t BF16_TB = 2048;

    if (nu == 0) return;

    if constexpr (ROLE == 0) {
        // Fill 1 tile of bf16 ones for rowsum reduction
        cb_reserve_back(CB_ONES, 1);
        uint32_t* o32 = reinterpret_cast<uint32_t*>(get_write_ptr(CB_ONES));
        for (uint32_t i = 0; i < 512; ++i) o32[i] = 0x3F803F80u;
        cb_push_back(CB_ONES, 1);

        // Load row-replicated 1+w [8 tiles] ONCE into L1
        const auto W = TensorAccessor(w_args, w_addr, BF16_TB);
        cb_reserve_back(CB_W, WT);
        const uint32_t lw = get_write_ptr(CB_W);
        for (uint32_t d = 0; d < WT; ++d) {
            noc_async_read_page(d, W, lw + d * BF16_TB);
        }
        noc_async_read_barrier();
        cb_push_back(CB_W, WT);

        const auto X   = TensorAccessor(x_args, x_addr, X_TB);
        const auto COS = TensorAccessor(cos_args, cos_addr, BF16_TB);
        const auto SIN = TensorAccessor(sin_args, sin_addr, BF16_TB);

        for (uint32_t i = 0; i < nu; ++i) {
            const uint32_t u = u0 + i;
            uint32_t r = u % ST;
            if (mf) r = (r + 1 == ST) ? 0 : (r + 1);
            cb_reserve_back(CB_X, WT);
            cb_reserve_back(CB_COS, RT);
            cb_reserve_back(CB_SIN, RT);
            const uint32_t lx = get_write_ptr(CB_X);
            const uint32_t lc = get_write_ptr(CB_COS);
            const uint32_t ls = get_write_ptr(CB_SIN);
            for (uint32_t d = 0; d < WT; ++d) {
                noc_async_read_page(u * WT + d, X, lx + d * X_TB);
            }
            for (uint32_t j = 0; j < RT; ++j) {
                noc_async_read_page(r * RT + j, COS, lc + j * BF16_TB);
                noc_async_read_page(r * RT + j, SIN, ls + j * BF16_TB);
            }
            noc_async_read_barrier();
            cb_push_back(CB_X, WT);
            cb_push_back(CB_COS, RT);
            cb_push_back(CB_SIN, RT);
        }
    } else {
        const auto OUT = TensorAccessor(out_args, out_addr, OUT_TB);
        for (uint32_t i = 0; i < nu; ++i) {
            const uint32_t u = u0 + i;
            cb_wait_front(CB_OUT, WT);
            const uint32_t lo = get_read_ptr(CB_OUT);
            for (uint32_t d = 0; d < WT; ++d) {
                noc_async_write_page(u * WT + d, OUT, lo + d * OUT_TB);
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_OUT, WT);
        }
        noc_async_write_barrier();
    }
}
