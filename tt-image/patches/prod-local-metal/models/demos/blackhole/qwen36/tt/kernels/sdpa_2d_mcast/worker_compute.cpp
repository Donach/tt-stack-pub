// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// QWEN36_SDPA_2D_MCAST (sdpa_2d_mcast.py): Worker compute (TRISC, LoFi, bf16 DEST) for 2D K/V
// multicast chunked causal FlashAttention-2 (Sq=256 [8 tiles], Sk=256 [8 tiles], Dh=256 [8 tiles]).
//
// Compile args: {SCALE_BITS, HAS_CS_TENSOR}
// RT args: {is_active, q_idx, S_tokens, chunk_start_static}

#include <cstdint>
#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

constexpr uint32_t cb_q         = 0;
constexpr uint32_t cb_mask      = 1;  // 2 tiles: [0]=causal diag, [1]=full -1e4
constexpr uint32_t cb_ones      = 2;  // 1 tile of 1.0 (bf16)
constexpr uint32_t cb_cs_w      = 3;  // optional chunk_start_idx
constexpr uint32_t cb_s         = 4;  // 64 tiles (8x8 bf16)
constexpr uint32_t cb_p         = 5;  // 64 tiles (8x8 bf16)
constexpr uint32_t cb_o_A       = 6;  // 64 tiles (8x8 bf16)
constexpr uint32_t cb_o_B       = 7;  // 64 tiles (8x8 bf16)
constexpr uint32_t cb_m_A       = 8;  // 8 tiles (bf16)
constexpr uint32_t cb_m_B       = 9;  // 8 tiles (bf16)
constexpr uint32_t cb_l_A       = 10; // 8 tiles (bf16)
constexpr uint32_t cb_l_B       = 11; // 8 tiles (bf16)
constexpr uint32_t cb_alpha     = 12; // 8 tiles (bf16)
constexpr uint32_t cb_m_chunk   = 13; // 8 tiles (bf16)
constexpr uint32_t cb_k_in      = 14; // 2*64 tiles (bf8_b)
constexpr uint32_t cb_v_in      = 15; // 2*64 tiles (bf4_b or bf8_b)
constexpr uint32_t cb_out       = 16; // 64 tiles (bf16)
constexpr uint32_t cb_slot_done = 24; // 1 tile handshake to worker_reader

void kernel_main() {
    constexpr uint32_t SCALE_BITS    = get_compile_time_arg_val(0);
    constexpr uint32_t HAS_CS_TENSOR = get_compile_time_arg_val(1);

    const uint32_t is_active          = get_arg_val<uint32_t>(0);
    const uint32_t q_idx              = get_arg_val<uint32_t>(1);
    const uint32_t S_tokens           = get_arg_val<uint32_t>(2);
    const uint32_t chunk_start_static = get_arg_val<uint32_t>(3);

    if (!is_active) return;

    uint32_t chunk_start = chunk_start_static;
    if constexpr (HAS_CS_TENSOR) {
        cb_wait_front(cb_cs_w, 1);
        const uint32_t cs_l1 = get_tile_address(cb_cs_w, 0);
        invalidate_l1_cache();
        chunk_start = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cs_l1);
        cb_pop_front(cb_cs_w, 1);
    }

    constexpr uint32_t SQ_T = 8u;
    constexpr uint32_t SK_T = 8u;
    constexpr uint32_t DH_T = 8u;
    constexpr uint32_t KC_TILES = 64u;

    const uint32_t prefix_kc = chunk_start / 256;
    const uint32_t my_end_kc = prefix_kc + q_idx + 1;

    compute_kernel_hw_startup(cb_q, cb_k_in, cb_s);
    cb_wait_front(cb_ones, 1);
    cb_wait_front(cb_q, KC_TILES);
    cb_wait_front(cb_mask, 2);

    // Pre-scale Q by scale ONCE in-place (64 tiles total instead of 64 * n_chunks at 200k!)
    reconfig_data_format_srca(cb_q);
    copy_init(cb_q);
    binop_with_scalar_tile_init();
    pack_reconfig_data_format(cb_q);
    for (uint32_t t = 0; t < KC_TILES; t += 4) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; ++j) {
            copy_tile(cb_q, j, j);
            mul_unary_tile(j, SCALE_BITS);
        }
        tile_regs_commit();
        cb_pop_front(cb_q, 4);
        cb_reserve_back(cb_q, 4);
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile(j, cb_q);
        }
        tile_regs_release();
        cb_push_back(cb_q, 4);
    }
    cb_wait_front(cb_q, KC_TILES);

    uint32_t cb_m_old = cb_m_A, cb_m_new = cb_m_B;
    uint32_t cb_l_old = cb_l_A, cb_l_new = cb_l_B;
    uint32_t cb_o_old = cb_o_A, cb_o_new = cb_o_B;

    for (uint32_t kc = 0; kc < my_end_kc; ++kc) {
        const bool is_first  = (kc == 0u);
        const bool is_causal = (kc == prefix_kc + q_idx);

        // -----------------------------------------------------------------
        // 1) S = Q_scaled @ K^T [+ causal mask] -> cb_s (8x8 bf16)
        // -----------------------------------------------------------------
        cb_wait_front(cb_k_in, KC_TILES);
        cb_reserve_back(cb_s, KC_TILES);
        reconfig_data_format(cb_k_in, cb_q);
        pack_reconfig_data_format(cb_s);
        matmul_block_init(cb_q, cb_k_in, /*transpose=*/1, /*ct=*/4, /*rt=*/1, /*kt=*/DH_T);

        for (uint32_t qr = 0; qr < SQ_T; ++qr) {
            for (uint32_t kb = 0; kb < SK_T; kb += 4) {
                tile_regs_acquire();
                if (is_causal) {
                    reconfig_data_format(cb_k_in, cb_q);
                    matmul_block_init(cb_q, cb_k_in, /*transpose=*/1, /*ct=*/4, /*rt=*/1, /*kt=*/DH_T);
                }
                for (uint32_t d = 0; d < DH_T; ++d) {
                    matmul_block(cb_q, cb_k_in, qr * DH_T + d, d * SK_T + kb, 0, /*transpose=*/1, /*ct=*/4, /*rt=*/1, /*kt=*/DH_T);
                }
                if (is_causal) {
                    reconfig_data_format(cb_ones, cb_mask);
                    add_tiles_init(cb_ones, cb_mask, true);
                    for (uint32_t j = 0; j < 4; ++j) {
                        const uint32_t kr = kb + j;
                        if (kr == qr) {
                            // Mask tile is pre-biased by -1.0f so (1.0f + (mask - 1.0f)) = mask
                            add_tiles(cb_ones, cb_mask, 0, 0, j);
                        } else if (kr > qr) {
                            add_tiles(cb_ones, cb_mask, 0, 1, j);
                        }
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < 4; ++j) {
                    pack_tile(j, cb_s);
                }
                tile_regs_release();
            }
        }
        cb_pop_front(cb_k_in, KC_TILES);
        cb_push_back(cb_s, KC_TILES);

        // -----------------------------------------------------------------
        // 2) m_new[qr] = max(m_old[qr], row_max(S[qr, 0..7]))
        // -----------------------------------------------------------------
        cb_wait_front(cb_s, KC_TILES);
        const uint32_t cb_m_dst = is_first ? cb_m_new : cb_m_chunk;
        cb_reserve_back(cb_m_dst, SQ_T);
        reconfig_data_format(cb_s, cb_ones);
        pack_reconfig_data_format(cb_m_dst);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_ones, cb_m_dst);
        binary_max_tile_init();

        for (uint32_t qr = 0; qr < SQ_T; ++qr) {
            tile_regs_acquire();
            for (uint32_t kr = 0; kr < SK_T; ++kr) {
                reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_ones, qr * SK_T + kr, 0, kr);
            }
            binary_max_tile(0, 1, 0);
            binary_max_tile(2, 3, 2);
            binary_max_tile(4, 5, 4);
            binary_max_tile(6, 7, 6);
            binary_max_tile(0, 2, 0);
            binary_max_tile(4, 6, 4);
            binary_max_tile(0, 4, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_m_dst);
            tile_regs_release();
        }
        reduce_uninit();
        cb_push_back(cb_m_dst, SQ_T);

        if (!is_first) {
            cb_wait_front(cb_m_old, SQ_T);
            cb_wait_front(cb_m_chunk, SQ_T);
            cb_reserve_back(cb_m_new, SQ_T);
            reconfig_data_format_srca(cb_m_old);
            copy_init(cb_m_old);
            binary_max_tile_init();
            pack_reconfig_data_format(cb_m_new);
            for (uint32_t qr = 0; qr < SQ_T; ++qr) {
                tile_regs_acquire();
                copy_tile(cb_m_old, qr, 0);
                copy_tile(cb_m_chunk, qr, 1);
                binary_max_tile(0, 1, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_m_new);
                tile_regs_release();
            }
            cb_pop_front(cb_m_chunk, SQ_T);
            cb_push_back(cb_m_new, SQ_T);
        }

        // -----------------------------------------------------------------
        // 3) P[qr, 0..7] = exp(S[qr, 0..7] - m_new[qr]) -> cb_p (bf16)
        // -----------------------------------------------------------------
        cb_wait_front(cb_m_new, SQ_T);
        cb_reserve_back(cb_p, KC_TILES);
        reconfig_data_format(cb_s, cb_m_new);
        sub_bcast_cols_init(cb_s, cb_m_new);
        exp_tile_init();
        pack_reconfig_data_format(cb_p);

        for (uint32_t qr = 0; qr < SQ_T; ++qr) {
            for (uint32_t kb = 0; kb < SK_T; kb += 4) {
                tile_regs_acquire();
                for (uint32_t j = 0; j < 4; ++j) {
                    sub_tiles_bcast_cols(cb_s, cb_m_new, qr * SK_T + kb + j, qr, j);
                    exp_tile(j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < 4; ++j) {
                    pack_tile(j, cb_p);
                }
                tile_regs_release();
            }
        }
        cb_pop_front(cb_s, KC_TILES);
        cb_push_back(cb_p, KC_TILES);

        // -----------------------------------------------------------------
        // 4) alpha[qr] = exp(m_old - m_new), l_new = row_sum(P) + alpha * l_old
        // -----------------------------------------------------------------
        if (!is_first) {
            cb_reserve_back(cb_alpha, SQ_T);
            reconfig_data_format(cb_m_old, cb_m_new);
            sub_init(cb_m_old, cb_m_new);
            exp_tile_init();
            pack_reconfig_data_format(cb_alpha);
            for (uint32_t qr = 0; qr < SQ_T; ++qr) {
                tile_regs_acquire();
                sub_tiles(cb_m_old, cb_m_new, qr, qr, 0);
                exp_tile(0, VectorMode::C);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_alpha);
                tile_regs_release();
            }
            cb_pop_front(cb_m_old, SQ_T);
            cb_push_back(cb_alpha, SQ_T);
        }

        cb_wait_front(cb_p, KC_TILES);
        cb_reserve_back(cb_l_new, SQ_T);
        reconfig_data_format(cb_ones, cb_p);
        pack_reconfig_data_format(cb_l_new);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_ones, cb_l_new);

        for (uint32_t qr = 0; qr < SQ_T; ++qr) {
            tile_regs_acquire();
            for (uint32_t kr = 0; kr < SK_T; ++kr) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_ones, qr * SK_T + kr, 0, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_l_new, qr);
            tile_regs_release();
        }
        reduce_uninit();

        if (!is_first) {
            cb_wait_front(cb_alpha, SQ_T);
            cb_wait_front(cb_l_old, SQ_T);
            reconfig_data_format(cb_l_old, cb_alpha);
            mul_init(cb_l_old, cb_alpha);
            pack_reconfig_l1_acc(1);
            for (uint32_t qr = 0; qr < SQ_T; ++qr) {
                tile_regs_acquire();
                mul_tiles(cb_l_old, cb_alpha, qr, qr, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(0, cb_l_new, qr);
                tile_regs_release();
            }
            pack_reconfig_l1_acc(0);
            cb_pop_front(cb_l_old, SQ_T);
        }
        cb_push_back(cb_l_new, SQ_T);

        // -----------------------------------------------------------------
        // 5) O_new = (alpha * O_old) + P @ V -> cb_o_new (8x8 bf16)
        // -----------------------------------------------------------------
        cb_wait_front(cb_v_in, KC_TILES);
        cb_reserve_back(cb_o_new, KC_TILES);
        pack_reconfig_data_format(cb_o_new);

        if (!is_first) {
            cb_wait_front(cb_o_old, KC_TILES);
            reconfig_data_format(cb_o_old, cb_alpha);
            mul_bcast_cols_init(cb_o_old, cb_alpha);
            for (uint32_t qr = 0; qr < SQ_T; ++qr) {
                for (uint32_t db = 0; db < DH_T; db += 4) {
                    tile_regs_acquire();
                    for (uint32_t j = 0; j < 4; ++j) {
                        mul_tiles_bcast_cols(cb_o_old, cb_alpha, qr * DH_T + db + j, qr, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0; j < 4; ++j) {
                        pack_tile<true>(j, cb_o_new, qr * DH_T + db + j);
                    }
                    tile_regs_release();
                }
            }
            cb_pop_front(cb_o_old, KC_TILES);
            cb_pop_front(cb_alpha, SQ_T);
            pack_reconfig_l1_acc(1);
        }

        reconfig_data_format(cb_v_in, cb_p);
        matmul_block_init(cb_p, cb_v_in, 0, 4, 1, SK_T);
        for (uint32_t qr = 0; qr < SQ_T; ++qr) {
            for (uint32_t db = 0; db < DH_T; db += 4) {
                tile_regs_acquire();
                for (uint32_t kr = 0; kr < SK_T; ++kr) {
                    matmul_block(cb_p, cb_v_in, qr * SK_T + kr, kr * DH_T + db, 0, 0, 4, 1, SK_T);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < 4; ++j) {
                    pack_tile<true>(j, cb_o_new, qr * DH_T + db + j);
                }
                tile_regs_release();
            }
        }
        if (!is_first) {
            pack_reconfig_l1_acc(0);
        }

        cb_pop_front(cb_p, KC_TILES);
        cb_pop_front(cb_v_in, KC_TILES);
        cb_push_back(cb_o_new, KC_TILES);

        // Signal worker_reader that this K/V slot is consumed -> credit multicaster
        cb_reserve_back(cb_slot_done, 1);
        cb_push_back(cb_slot_done, 1);

        // Swap ping-pong buffers
        uint32_t tmp;
        tmp = cb_m_old; cb_m_old = cb_m_new; cb_m_new = tmp;
        tmp = cb_l_old; cb_l_old = cb_l_new; cb_l_new = tmp;
        tmp = cb_o_old; cb_o_old = cb_o_new; cb_o_new = tmp;
    }

    // -----------------------------------------------------------------
    // 6) Final normalization: out = O_old * recip(l_old) -> cb_out (bf16)
    // -----------------------------------------------------------------
    cb_wait_front(cb_l_old, SQ_T);
    cb_reserve_back(cb_alpha, SQ_T);
    reconfig_data_format_srca(cb_l_old);
    copy_init(cb_l_old);
    recip_tile_init();
    pack_reconfig_data_format(cb_alpha);
    for (uint32_t qr = 0; qr < SQ_T; ++qr) {
        tile_regs_acquire();
        copy_tile(cb_l_old, qr, 0);
        recip_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_alpha);
        tile_regs_release();
    }
    cb_pop_front(cb_l_old, SQ_T);
    cb_pop_front(cb_m_old, SQ_T);
    cb_push_back(cb_alpha, SQ_T);

    cb_wait_front(cb_o_old, KC_TILES);
    cb_wait_front(cb_alpha, SQ_T);
    cb_reserve_back(cb_out, KC_TILES);
    reconfig_data_format(cb_o_old, cb_alpha);
    mul_bcast_cols_init(cb_o_old, cb_alpha);
    pack_reconfig_data_format(cb_out);
    for (uint32_t qr = 0; qr < SQ_T; ++qr) {
        for (uint32_t db = 0; db < DH_T; db += 4) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; ++j) {
                mul_tiles_bcast_cols(cb_o_old, cb_alpha, qr * DH_T + db + j, qr, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; ++j) {
                pack_tile(j, cb_out);
            }
            tile_regs_release();
        }
    }
    cb_pop_front(cb_o_old, KC_TILES);
    cb_pop_front(cb_alpha, SQ_T);
    cb_push_back(cb_out, KC_TILES);

    cb_pop_front(cb_q, KC_TILES);
    cb_pop_front(cb_mask, 2);
    cb_pop_front(cb_ones, 1);
}
