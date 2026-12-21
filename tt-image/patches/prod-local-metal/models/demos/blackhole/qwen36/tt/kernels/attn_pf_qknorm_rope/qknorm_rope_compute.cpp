// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// QWEN36_PREFILL_QK_NORM_ROPE_FUSE (attn_pf_qknorm_rope.py): 110-core TRISC compute for
// fused RMSNorm(x, 1+w, eps=1e-6) + HF split-half partial RoPE (rope_dim=64) + optional bf8_b pack.
//
// Compile args: {EPS_BITS, INV_HD_BITS}
// RT args: {nu}

#include <cstdint>
#define REDUCE_OP (PoolType::SUM)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

constexpr uint32_t CB_X    = 0;
constexpr uint32_t CB_W    = 1;
constexpr uint32_t CB_COS  = 2;
constexpr uint32_t CB_SIN  = 3;
constexpr uint32_t CB_ONES = 4;
constexpr uint32_t CB_SQ   = 5;  // 8 tiles bf16
constexpr uint32_t CB_INV  = 6;  // 1 tile bf16
constexpr uint32_t CB_NORM = 7;  // 8 tiles bf16
constexpr uint32_t CB_R01  = 8;  // 2 tiles bf16
constexpr uint32_t CB_TMP  = 9;  // 2 tiles bf16
constexpr uint32_t CB_OUT  = 16; // 8 tiles (bf8_b or bf16)

void kernel_main() {
    constexpr uint32_t EPS_BITS    = get_compile_time_arg_val(0); // 1e-6
    constexpr uint32_t INV_HD_BITS = get_compile_time_arg_val(1); // 1/256
    const uint32_t nu              = get_arg_val<uint32_t>(0);
    if (nu == 0) return;

    constexpr uint32_t WT = 8;

    compute_kernel_hw_startup(CB_X, CB_X, CB_SQ);
    cb_wait_front(CB_ONES, 1);
    cb_wait_front(CB_W, WT);

    for (uint32_t i = 0; i < nu; ++i) {
        cb_wait_front(CB_X, WT);
        cb_wait_front(CB_COS, 2);
        cb_wait_front(CB_SIN, 2);

        // 1) sq[0..7] = x[0..7] * x[0..7]
        cb_reserve_back(CB_SQ, WT);
        reconfig_data_format(CB_X, CB_X);
        mul_tiles_init(CB_X, CB_X);
        pack_reconfig_data_format(CB_SQ);
        for (uint32_t b = 0; b < WT; b += 4) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; ++j) {
                mul_tiles(CB_X, CB_X, b + j, b + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; ++j) {
                pack_tile(j, CB_SQ);
            }
            tile_regs_release();
        }
        cb_push_back(CB_SQ, WT);

        // 2) inv = rsqrt(row_sum(sq[0..7]) * (1/256) + eps)
        cb_wait_front(CB_SQ, WT);
        cb_reserve_back(CB_INV, 1);
        reconfig_data_format(CB_SQ, CB_ONES);
        pack_reconfig_data_format(CB_INV);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQ, CB_ONES, CB_INV);
        binop_with_scalar_tile_init();
        rsqrt_tile_init();
        tile_regs_acquire();
        for (uint32_t d = 0; d < WT; ++d) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQ, CB_ONES, d, 0, 0);
        }
        mul_unary_tile(0, INV_HD_BITS);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_INV);
        tile_regs_release();
        reduce_uninit();
        cb_pop_front(CB_SQ, WT);
        cb_push_back(CB_INV, 1);

        // 3) norm[0..7] = x[0..7] * inv (bcast cols)
        cb_wait_front(CB_INV, 1);
        cb_reserve_back(CB_NORM, WT);
        reconfig_data_format(CB_X, CB_INV);
        mul_bcast_cols_init(CB_X, CB_INV);
        pack_reconfig_data_format(CB_NORM);
        for (uint32_t b = 0; b < WT; b += 4) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; ++j) {
                mul_tiles_bcast_cols(CB_X, CB_INV, b + j, 0, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; ++j) {
                pack_tile(j, CB_NORM);
            }
            tile_regs_release();
        }
        cb_pop_front(CB_X, WT);
        cb_pop_front(CB_INV, 1);
        cb_push_back(CB_NORM, WT);

        // 4a) r01[0..1] = norm[0..1] * w[0..1] (bf16 for RoPE)
        cb_wait_front(CB_NORM, WT);
        cb_reserve_back(CB_R01, 2);
        reconfig_data_format(CB_NORM, CB_W);
        mul_tiles_init(CB_NORM, CB_W);
        pack_reconfig_data_format(CB_R01);
        tile_regs_acquire();
        mul_tiles(CB_NORM, CB_W, 0, 0, 0);
        mul_tiles(CB_NORM, CB_W, 1, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_R01);
        pack_tile(1, CB_R01);
        tile_regs_release();
        cb_push_back(CB_R01, 2);

        // 4b) RoPE tile 0 = r0*c0 - r1*s0; tile 1 = r1*c1 + r0*s1 -> CB_OUT[0..1]
        cb_wait_front(CB_R01, 2);
        cb_reserve_back(CB_OUT, WT);

        // out[0] = r0 * c0 - r1 * s0
        cb_reserve_back(CB_TMP, 2);
        reconfig_data_format(CB_R01, CB_COS);
        mul_tiles_init(CB_R01, CB_COS);
        pack_reconfig_data_format(CB_TMP);
        tile_regs_acquire();
        mul_tiles(CB_R01, CB_COS, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_TMP);
        tile_regs_release();

        reconfig_data_format(CB_R01, CB_SIN);
        mul_tiles_init(CB_R01, CB_SIN);
        tile_regs_acquire();
        mul_tiles(CB_R01, CB_SIN, 1, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_TMP);
        tile_regs_release();
        cb_push_back(CB_TMP, 2);

        cb_wait_front(CB_TMP, 2);
        reconfig_data_format(CB_TMP, CB_TMP);
        sub_tiles_init(CB_TMP, CB_TMP);
        pack_reconfig_data_format(CB_OUT);
        tile_regs_acquire();
        sub_tiles(CB_TMP, CB_TMP, 0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_OUT);
        tile_regs_release();
        cb_pop_front(CB_TMP, 2);

        // out[1] = r1 * c1 + r0 * s1
        cb_reserve_back(CB_TMP, 2);
        reconfig_data_format(CB_R01, CB_COS);
        mul_tiles_init(CB_R01, CB_COS);
        pack_reconfig_data_format(CB_TMP);
        tile_regs_acquire();
        mul_tiles(CB_R01, CB_COS, 1, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_TMP);
        tile_regs_release();

        reconfig_data_format(CB_R01, CB_SIN);
        mul_tiles_init(CB_R01, CB_SIN);
        tile_regs_acquire();
        mul_tiles(CB_R01, CB_SIN, 0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_TMP);
        tile_regs_release();
        cb_push_back(CB_TMP, 2);

        cb_wait_front(CB_TMP, 2);
        reconfig_data_format(CB_TMP, CB_TMP);
        add_tiles_init(CB_TMP, CB_TMP);
        pack_reconfig_data_format(CB_OUT);
        tile_regs_acquire();
        add_tiles(CB_TMP, CB_TMP, 0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_OUT);
        tile_regs_release();
        cb_pop_front(CB_TMP, 2);
        cb_pop_front(CB_R01, 2);
        cb_pop_front(CB_COS, 2);
        cb_pop_front(CB_SIN, 2);

        // 4c) pass-through tiles [2..7] = norm[2..7] * w[2..7] -> CB_OUT[2..7]
        reconfig_data_format(CB_NORM, CB_W);
        mul_tiles_init(CB_NORM, CB_W);
        pack_reconfig_data_format(CB_OUT);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; ++j) {
            mul_tiles(CB_NORM, CB_W, 2 + j, 2 + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile(j, CB_OUT);
        }
        tile_regs_release();

        tile_regs_acquire();
        mul_tiles(CB_NORM, CB_W, 6, 6, 0);
        mul_tiles(CB_NORM, CB_W, 7, 7, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_OUT);
        pack_tile(1, CB_OUT);
        tile_regs_release();

        cb_pop_front(CB_NORM, WT);
        cb_push_back(CB_OUT, WT);
    }
    cb_pop_front(CB_W, WT);
    cb_pop_front(CB_ONES, 1);
}
