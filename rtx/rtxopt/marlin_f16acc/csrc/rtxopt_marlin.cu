// rtxopt_marlin: vLLM 0.32.0 Marlin (csrc/quantization/marlin, Apache-2.0) rebuilt for lever RTXOPT_MARLIN_F16ACC.
// One kernel family: bf16 activations in memory (converted to fp16 in registers), uint4b8 weights, fp16 group-128
// scales, fp16 tensor-core accumulation for thread_m_blocks <= RTXOPT_F16ACC_MAX_MB (fp32 above), bf16 output,
// fp32 cross-block reduction. Built by build.py (sm_86). Op: torch.ops.<RTXOPT_LIB>.gemm.
#ifndef MARLIN_NAMESPACE_NAME
  #define MARLIN_NAMESPACE_NAME rtxopt_marlin
#endif
#include "kernel.h"
#include "marlin_template.h"
#include <torch/all.h>
#include <torch/library.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace MARLIN_NAMESPACE_NAME {
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4B8.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 256, 1, 8, 8, true, 4, 8, false>( MARLIN_KERNEL_PARAMS );
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4B8.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 128, 1, 8, 4, true, 4, 8, false>( MARLIN_KERNEL_PARAMS );
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4B8.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 128, 1, 4, 8, true, 4, 8, false>( MARLIN_KERNEL_PARAMS );
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4B8.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 256, 1, 8, 8, false, 4, 8, false>( MARLIN_KERNEL_PARAMS );
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4B8.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 128, 1, 8, 4, false, 4, 8, false>( MARLIN_KERNEL_PARAMS );
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4B8.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 128, 1, 4, 8, false, 4, 8, false>( MARLIN_KERNEL_PARAMS );
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4B8.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 256, 2, 16, 4, false, 4, 8, false>( MARLIN_KERNEL_PARAMS );
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4B8.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 128, 2, 8, 4, false, 4, 8, false>( MARLIN_KERNEL_PARAMS );
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4B8.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 128, 2, 4, 8, false, 4, 8, false>( MARLIN_KERNEL_PARAMS );
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4B8.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 256, 3, 16, 4, false, 4, 8, false>( MARLIN_KERNEL_PARAMS );
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4B8.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 128, 3, 8, 4, false, 4, 8, false>( MARLIN_KERNEL_PARAMS );
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4B8.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 128, 3, 4, 8, false, 4, 8, false>( MARLIN_KERNEL_PARAMS );
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4B8.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 256, 4, 16, 4, false, 4, 8, false>( MARLIN_KERNEL_PARAMS );
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4B8.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 128, 4, 8, 4, false, 4, 8, false>( MARLIN_KERNEL_PARAMS );
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4B8.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 128, 4, 4, 8, false, 4, 8, false>( MARLIN_KERNEL_PARAMS );
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4B8.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 256, 2, 8, 8, false, 4, 8, false>( MARLIN_KERNEL_PARAMS );
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4B8.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 256, 3, 8, 8, false, 4, 8, false>( MARLIN_KERNEL_PARAMS );
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4B8.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 256, 4, 8, 8, false, 4, 8, false>( MARLIN_KERNEL_PARAMS );
#ifdef RTXOPT_F16IN_ONLY
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4B8.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 128, 1, 8, 4, true, 2, 8, false>( MARLIN_KERNEL_PARAMS );
#endif

__global__ void MarlinDefault(MARLIN_KERNEL_PARAMS){};
using MarlinFuncPtr = void (*)(MARLIN_KERNEL_PARAMS);

typedef struct {
  int thread_k;
  int thread_n;
  int num_threads;
} thread_config_t;

thread_config_t small_batch_thread_configs[] = {
    // Ordered by priority

    // thread_k, thread_n, num_threads
    {128, 128, 256},
    {64, 128, 128},
    {128, 64, 128}};

thread_config_t large_batch_thread_configs[] = {
    // Ordered by priority

    // thread_k, thread_n, num_threads
    {64, 256, 256},
    {64, 128, 128},
    {128, 64, 128}};

typedef struct {
  int blocks_per_sm;
  thread_config_t tb_cfg;
} exec_config_t;

int get_scales_cache_size(thread_config_t const& th_config, int prob_m,
                          int prob_n, int prob_k, int num_bits, int group_size,
                          int stages) {
  int tb_n = th_config.thread_n;
  int tb_k = th_config.thread_k;

  // Get max scale groups per thread-block
  int tb_groups;
  if (group_size == -1) {
    tb_groups = 1;
  } else {
    tb_groups = div_ceil(tb_k, group_size);
  }

  int tb_scales = tb_groups * tb_n * 2;
  return tb_scales * stages;
}

int get_kernel_cache_size(thread_config_t const& th_config, int thread_m_blocks,
                          int prob_m, int prob_n, int prob_k, int num_bits,
                          int group_size, int has_zp, bool is_zp_float,
                          bool is_a_8bit, int stages) {
  int pack_factor = 32 / num_bits;

  // Get B size
  int tb_k = th_config.thread_k;
  int tb_n = th_config.thread_n;
  int tb_m = thread_m_blocks * 16;
  int sh_a_size = stages * (tb_m * tb_k) * (is_a_8bit ? 1 : 2);
  int sh_b_size = stages * (tb_k * tb_n / pack_factor) * 4;
  int sh_red_size = tb_m * (tb_n + 8) * 2;
  int sh_bias_size = tb_n * 2;
  int tmp_size =
      (sh_b_size > sh_red_size ? sh_red_size : sh_b_size) + sh_bias_size;
  tmp_size = max(max(sh_b_size, sh_red_size), tmp_size);

  int sh_s_size = get_scales_cache_size(th_config, prob_m, prob_n, prob_k,
                                        num_bits, group_size, stages);
  int sh_zp_size = 0;
  if (has_zp) {
    if (is_zp_float)
      sh_zp_size = sh_s_size;
    else if (num_bits == 4)
      sh_zp_size = sh_s_size / 4;
    else if (num_bits == 8)
      sh_zp_size = sh_s_size / 2;
  }

  int total_size = tmp_size + sh_a_size + sh_s_size + sh_zp_size;

  return total_size;
}

bool is_valid_config(thread_config_t const& th_config, int thread_m_blocks,
                     int prob_m, int prob_n, int prob_k, int num_bits,
                     int group_size, int has_zp, bool is_zp_float,
                     bool is_a_8bit, int stages, int max_shared_mem) {
  // Sanity
  if (th_config.thread_k == -1 || th_config.thread_n == -1 ||
      th_config.num_threads == -1) {
    return false;
  }

  // Verify K/N are divisible by thread K/N
  if (prob_k % th_config.thread_k != 0 || prob_n % th_config.thread_n != 0) {
    return false;
  }

  // Verify min for thread K/N
  if (th_config.thread_n < min_thread_n || th_config.thread_k < min_thread_k) {
    return false;
  }

  // num_threads must be at least 128 (= 4 warps)
  if (th_config.num_threads < 128) {
    return false;
  }

  // Check that pipeline fits into cache
  int cache_size = get_kernel_cache_size(
      th_config, thread_m_blocks, prob_m, prob_n, prob_k, num_bits, group_size,
      has_zp, is_zp_float, is_a_8bit, stages);
  return cache_size <= max_shared_mem;
}

MarlinFuncPtr get_marlin_kernel(const vllm::ScalarType a_type,
                                const vllm::ScalarType b_type,
                                const vllm::ScalarType c_type,
                                const vllm::ScalarType s_type,
                                int thread_m_blocks, int thread_n_blocks,
                                int thread_k_blocks, bool m_block_size_8,
                                bool has_zp, int group_blocks, int threads,
                                bool is_zp_float, int stages) {
  int num_bits = b_type.size_bits();
  auto kernel = MarlinDefault;

  #include "rtx_kernel_selector.h"

  return kernel;
}

exec_config_t determine_exec_config(
    const vllm::ScalarType& a_type, const vllm::ScalarType& b_type,
    const vllm::ScalarType& c_type, const vllm::ScalarType& s_type, int prob_m,
    int prob_n, int prob_k, int thread_m_blocks, bool m_block_size_8,
    int num_bits, int group_size, bool has_zp, bool is_zp_float, int is_a_8bit,
    int stages, int max_shared_mem, int sms) {
  exec_config_t exec_cfg = exec_config_t{1, thread_config_t{-1, -1, -1}};
  thread_config_t* thread_configs = thread_m_blocks > 1
                                        ? large_batch_thread_configs
                                        : small_batch_thread_configs;
  int thread_configs_size =
      thread_m_blocks > 1
          ? sizeof(large_batch_thread_configs) / sizeof(thread_config_t)
          : sizeof(small_batch_thread_configs) / sizeof(thread_config_t);

  for (int i = 0; i < thread_configs_size; i++) {
    thread_config_t th_config = thread_configs[i];

    if (!is_valid_config(th_config, thread_m_blocks, prob_m, prob_n, prob_k,
                         num_bits, group_size, has_zp, is_zp_float, is_a_8bit,
                         stages, max_shared_mem - 512)) {
      continue;
    }

    int cache_size = get_kernel_cache_size(
        th_config, thread_m_blocks, prob_m, prob_n, prob_k, num_bits,
        group_size, has_zp, is_zp_float, is_a_8bit, stages);

    int group_blocks = group_size == -1 ? -1 : group_size / 16;

    auto kernel = get_marlin_kernel(
        a_type, b_type, c_type, s_type, thread_m_blocks,
        th_config.thread_n / 16, th_config.thread_k / 16, m_block_size_8,
        has_zp, group_blocks, th_config.num_threads, is_zp_float, stages);

    if (kernel == MarlinDefault) continue;

    return {1, th_config};
  }

  return exec_cfg;
}

#if defined(RTXOPT_BF16_OUT_ONLY) || defined(RTXOPT_F16IN_ONLY)
__global__ void bf16_to_f16_sat_2d_vec8(const uint4* __restrict__ src, uint4* __restrict__ dst,
                                        int rows, int k_vec8, int lda_vec8) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = rows * k_vec8;
  if (idx >= total) return;
  int r = idx / k_vec8;
  int c = idx - r * k_vec8;
  uint4 v = src[(int64_t)r * lda_vec8 + c];
  uint4 o;
  o.x = rtxopt_bf16x2_to_half2_sat(v.x);
  o.y = rtxopt_bf16x2_to_half2_sat(v.y);
  o.z = rtxopt_bf16x2_to_half2_sat(v.z);
  o.w = rtxopt_bf16x2_to_half2_sat(v.w);
  dst[idx] = o;
}
#endif

void marlin_mm(const void* A, const void* B, void* C, void* C_tmp, void* b_bias,
               void* a_s, void* b_s, void* g_s, void* zp, int prob_m,
               int prob_n, int prob_k, int lda, void* workspace,
               vllm::ScalarType const& a_type, vllm::ScalarType const& b_type,
               vllm::ScalarType const& c_type, vllm::ScalarType const& s_type,
               bool has_bias, bool has_zp, int num_groups, int group_size,
               int dev, cudaStream_t stream, int thread_k_init,
               int thread_n_init, int sms, bool use_atomic_add,
               bool use_fp32_reduce, bool is_zp_float) {
  bool is_a_8bit = a_type.size_bits() == 8;
  TORCH_CHECK(prob_m > 0 && prob_n > 0 && prob_k > 0, "Invalid MNK = [",
                  prob_m, ", ", prob_n, ", ", prob_k, "]");

  int group_blocks;
  if (group_size == -1) {
    group_blocks = -1;
  } else {
    group_blocks = group_size / 16;
    TORCH_CHECK(prob_k % group_blocks == 0, "prob_k = ", prob_k,
                    " is not divisible by group_blocks = ", group_blocks);
  }

  int num_bits = b_type.size_bits();
  const int4* A_ptr = (const int4*)A;
  const int4* B_ptr = (const int4*)B;
  int4* C_ptr = (int4*)C;
  int4* C_tmp_ptr = (int4*)C_tmp;

  const int4* bias_ptr = (const int4*)b_bias;
  const float* a_s_ptr = (const float*)a_s;
  const int4* b_s_ptr = (const int4*)b_s;
  const float* g_s_ptr = (const float*)g_s;

  const int4* zp_ptr = (const int4*)zp;
  int* locks = (int*)workspace;

  int max_shared_mem = 0;
  cudaDeviceGetAttribute(&max_shared_mem,
                         cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  TORCH_CHECK(max_shared_mem > 0);

  int major_capability, minor_capability;
  cudaDeviceGetAttribute(&major_capability, cudaDevAttrComputeCapabilityMajor,
                         dev);
  cudaDeviceGetAttribute(&minor_capability, cudaDevAttrComputeCapabilityMinor,
                         dev);
  TORCH_CHECK(major_capability * 10 + minor_capability >= 75,
                  "marlin kernel only support Turing or newer GPUs.");
  int stages = 4;
  if (major_capability == 7 && minor_capability == 5) {
    stages = 2;
    TORCH_CHECK(a_type == vllm::kFloat16 || a_type == vllm::kS8,
                    "Turing only support FP16 or INT8 activation.");
  }
  if (a_type == vllm::kFE4M3fn) {
    TORCH_CHECK(major_capability * 10 + minor_capability >= 89,
                    "FP8 only support Ada Lovelace or newer GPUs.");
    TORCH_CHECK(
        major_capability * 10 + minor_capability == 89 ||
            major_capability == 12,
        "Marlin W4A8-FP8 only support SM89 or SM12x device (It is slower than "
        "Marlin W4A16 on other devices).");
  }

  int max_par = 16;
  if (prob_n <= 4096) max_par = 16 * 8;
  int max_shared_mem_new = max_shared_mem;
  int rest_m = prob_m;
  int max_thread_m_blocks = 4;
  while (rest_m) {
    int par_count = rest_m / (max_thread_m_blocks * 16);
    if (par_count > max_par) par_count = max_par;
    int prob_m_split =
        par_count > 0 ? (par_count * (max_thread_m_blocks * 16)) : rest_m;

    int thread_k = thread_k_init;
    int thread_n = thread_n_init;

    int thread_m_blocks = min(div_ceil(prob_m_split, 16), max_thread_m_blocks);
    int m_block_size_8 = prob_m_split <= 8 && a_type.size_bits() == 16;

    // Set thread config
    exec_config_t exec_cfg;
    thread_config_t thread_tfg;
    int stages_eff = stages;
    int blocks_override = -1;
    bool fp32_reduce_eff = use_fp32_reduce;
    if (thread_k != -1 && thread_n != -1) {
      thread_tfg = thread_config_t{thread_k, thread_n, ((thread_k == 128 && thread_n == 128) || (thread_k == 64 && thread_n == 256)) ? 256 : 128};
      exec_cfg = exec_config_t{1, thread_tfg};
      TORCH_CHECK(prob_n % thread_n == 0, "prob_n = ", prob_n,
                      " is not divisible by thread_n = ", thread_n);
      TORCH_CHECK(prob_k % thread_k == 0, "prob_k = ", prob_k,
                      " is not divisible by thread_k = ", thread_k);
    } else {
      // Auto config
#ifdef RTXOPT_F16IN_ONLY
      // nv-bw80 Take 8C sm_86 (68 SMs) paired-160W optimal tile/grid/stage/reduce table for decode M <= 32.
      thread_tfg = {-1, -1, -1};
      exec_cfg = {1, thread_tfg};
      if (prob_m_split <= 32 && a_type == vllm::kFloat16 && b_type == vllm::kU4B8 && group_size == 128 && sms == 68) {
        thread_config_t pick = {-1, -1, -1};
        int stg_pick = 4;
        int grid_pick = 68;
        bool red32_pick = true;
        if (thread_m_blocks == 1 && m_block_size_8) {
          if (prob_n == 8704 && prob_k == 5120)      { pick = {128, 64, 128}; grid_pick = 136; red32_pick = true; }
          else if (prob_n == 5120 && prob_k == 4352) { pick = {128, 128, 256}; grid_pick = 40; red32_pick = false; }
          else if (prob_n == 4096 && prob_k == 5120) { pick = {128, 64, 128}; grid_pick = 64; red32_pick = false; }
          else if (prob_n == 5120 && prob_k == 1536) { pick = {64, 128, 128}; stg_pick = 2; grid_pick = 136; red32_pick = true; }
          else if (prob_n == 3584 && prob_k == 5120) { pick = {128, 64, 128}; grid_pick = 56; red32_pick = false; }
        } else if (thread_m_blocks == 1 && !m_block_size_8) {
          if (prob_n == 8704 && prob_k == 5120)      { pick = {64, 128, 128}; grid_pick = 68; red32_pick = false; }
          else if (prob_n == 5120 && prob_k == 4352) { pick = {128, 128, 256}; grid_pick = 40; red32_pick = false; }
          else if (prob_n == 4096 && prob_k == 5120) { pick = {128, 64, 128}; grid_pick = 68; red32_pick = false; }
          else if (prob_n == 5120 && prob_k == 1536) { pick = {64, 128, 128}; grid_pick = 68; red32_pick = true; }
          else if (prob_n == 3584 && prob_k == 5120) { pick = {128, 64, 128}; grid_pick = 68; red32_pick = false; }
        } else if (thread_m_blocks == 2) {
          if (prob_n == 8704 && prob_k == 5120)      { pick = {64, 256, 256}; grid_pick = 68; red32_pick = false; }
          else if (prob_n == 5120 && prob_k == 4352) { pick = {64, 128, 128}; grid_pick = 68; red32_pick = false; }
          else if (prob_n == 4096 && prob_k == 5120) { pick = {128, 128, 256}; grid_pick = 64; red32_pick = false; }
          else if (prob_n == 5120 && prob_k == 1536) { pick = {64, 128, 128}; grid_pick = 68; red32_pick = false; }
          else if (prob_n == 3584 && prob_k == 5120) { pick = {128, 128, 256}; grid_pick = 56; red32_pick = false; }
        }
        int bps_cap = (grid_pick > sms) ? 2 : 1;
        int smem_cap = bps_cap > 1 ? (max_shared_mem / bps_cap - 1024) : max_shared_mem;
        if (pick.thread_k != -1 && is_valid_config(pick, thread_m_blocks, prob_m_split, prob_n, prob_k,
                                                   num_bits, group_size, has_zp, is_zp_float, is_a_8bit,
                                                   stg_pick, smem_cap)) {
          thread_tfg = pick;
          exec_cfg = {bps_cap, pick};
          stages_eff = stg_pick;
          blocks_override = grid_pick;
          fp32_reduce_eff = red32_pick;
        }
      }
      if (thread_tfg.thread_k == -1) {
#elif defined(RTXOPT_BF16_OUT_ONLY)
      // nv-bw80 sm_86 (68 SMs) paired-160W optimal tile selection for decode M <= 32.
      thread_tfg = {-1, -1, -1};
      exec_cfg = {1, thread_tfg};
      if (prob_m_split <= 32 && a_type == vllm::kFloat16 && b_type == vllm::kU4B8 && group_size == 128) {
        thread_config_t pick = {-1, -1, -1};
        int bps = 1;
        if (thread_m_blocks == 2) {
          if (prob_n == 5120 && prob_k % 64 == 0) pick = {64, 128, 128};
          else if (prob_n % 128 == 0 && prob_k % 128 == 0) pick = {128, 128, 256};
        } else if (thread_m_blocks == 1 && !m_block_size_8) {
          if (prob_n == 3584 && prob_k % 128 == 0) pick = {128, 64, 128};
          else if (prob_n % 128 == 0 && prob_k % 64 == 0) pick = {64, 128, 128};
        } else if (thread_m_blocks == 1 && m_block_size_8) {
          if (prob_n >= 5120 && prob_k >= 4096 && prob_n % 128 == 0 && prob_k % 64 == 0) pick = {64, 128, 128};
          else if (prob_n % 64 == 0 && prob_k % 128 == 0) {
            pick = {128, 64, 128};
            bps = (prob_k <= 2048) ? 2 : 1;
          }
        }
        int smem_cap = bps > 1 ? (max_shared_mem / bps - 1024) : max_shared_mem;
        if (pick.thread_k != -1 && is_valid_config(pick, thread_m_blocks, prob_m_split, prob_n, prob_k,
                                                   num_bits, group_size, has_zp, is_zp_float, is_a_8bit,
                                                   stages, smem_cap)) {
          thread_tfg = pick;
          exec_cfg = {bps, pick};
        }
      }
      if (thread_tfg.thread_k == -1) {
#endif
      exec_cfg = determine_exec_config(
          a_type, b_type, c_type, s_type, prob_m_split, prob_n, prob_k,
          thread_m_blocks, m_block_size_8, num_bits, group_size, has_zp,
          is_zp_float, is_a_8bit, stages, max_shared_mem, sms);
      thread_tfg = exec_cfg.tb_cfg;
      if (thread_tfg.thread_n != -1) {
        if (prob_n / thread_tfg.thread_n *
                div_ceil(prob_m_split, thread_m_blocks * 16) * 4 <=
            sms) {
          if (is_valid_config({128, 64, 128}, thread_m_blocks, prob_m_split,
                              prob_n, prob_k, num_bits, group_size, has_zp,
                              is_zp_float, is_a_8bit, stages,
                              max_shared_mem_new)) {
            thread_tfg = {128, 64, 128};
            exec_cfg = {1, thread_tfg};
          }
        }
      }
#if defined(RTXOPT_BF16_OUT_ONLY) || defined(RTXOPT_F16IN_ONLY)
      }
#endif

      if (thread_tfg.thread_k == -1 && max_thread_m_blocks > 1) {
        max_thread_m_blocks--;
        continue;
      }
    }

    int num_threads = thread_tfg.num_threads;
    thread_k = thread_tfg.thread_k;
    thread_n = thread_tfg.thread_n;
    int blocks = blocks_override > 0 ? blocks_override : (sms * exec_cfg.blocks_per_sm);
    max_shared_mem_new = max_shared_mem;
    if (exec_cfg.blocks_per_sm > 1)
      max_shared_mem_new = max_shared_mem / exec_cfg.blocks_per_sm - 1024;

    int thread_k_blocks = thread_k / 16;
    int thread_n_blocks = thread_n / 16;

    TORCH_CHECK(
        is_valid_config(thread_tfg, thread_m_blocks, prob_m_split, prob_n,
                        prob_k, num_bits, group_size, has_zp, is_zp_float,
                        is_a_8bit, stages_eff, max_shared_mem_new),
        "Invalid thread config: thread_m_blocks = ", thread_m_blocks,
        ", thread_k = ", thread_tfg.thread_k,
        ", thread_n = ", thread_tfg.thread_n,
        ", num_threads = ", thread_tfg.num_threads, " for MKN = [", prob_m,
        ", ", prob_k, ", ", prob_n, "] and num_bits = ", num_bits,
        ", prob_m_split = ", prob_m_split, ", group_size = ", group_size,
        ", has_zp = ", has_zp, ", is_zp_float = ", is_zp_float,
        ", stages = ", stages_eff, ", max_shared_mem_new = ", max_shared_mem_new);

    auto kernel = get_marlin_kernel(
        a_type, b_type, c_type, s_type, thread_m_blocks, thread_n_blocks,
        thread_k_blocks, m_block_size_8, has_zp, group_blocks, num_threads,
        is_zp_float, stages_eff);

    if (kernel == MarlinDefault) {
      TORCH_CHECK(
          false, "Unsupported shapes: MNK = [", prob_m, ", ", prob_n, ", ",
          prob_k, "]", ", num_groups = ", num_groups,
          ", group_size = ", group_size, ", prob_m_split = ", prob_m_split,
          ", thread_m_blocks = ", thread_m_blocks,
          ", thread_n_blocks = ", thread_n_blocks,
          ", thread_k_blocks = ", thread_k_blocks,
          ", num_threads = ", num_threads, ", num_bits = ", num_bits);
    }

    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         max_shared_mem_new);

    bool part_use_atomic_add =
        use_atomic_add && div_ceil(prob_m_split, 64) * prob_n <= 2048;

    const int4* A_launch = A_ptr;
    int lda_launch = lda;
#ifdef RTXOPT_BF16_OUT_ONLY
    at::Tensor a_f16_chunk;
    if (thread_m_blocks == 2 && a_type == vllm::kFloat16) {
      a_f16_chunk = at::empty({prob_m_split, prob_k},
                              at::TensorOptions().dtype(at::kHalf).device(at::kCUDA, dev));
      int k_vec8 = prob_k / 8;
      int lda_vec8 = lda / 8;
      int total_v8 = prob_m_split * k_vec8;
      int cblocks = (total_v8 + 255) / 256;
      bf16_to_f16_sat_2d_vec8<<<cblocks, 256, 0, stream>>>(
          (const uint4*)A_ptr, (uint4*)a_f16_chunk.data_ptr(), prob_m_split, k_vec8, lda_vec8);
      A_launch = (const int4*)a_f16_chunk.data_ptr();
      lda_launch = prob_k;
    }
#endif

    at::Tensor c_tmp_lazy;
    int4* c_tmp_launch = C_tmp_ptr;
    if (fp32_reduce_eff && c_tmp_launch == nullptr) {
      int max_m_blk = std::min<int>((prob_m_split + 15) / 16 * 16, 64);
      c_tmp_lazy = at::empty({(int64_t)blocks * max_m_blk * max_thread_n},
                             at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev));
      c_tmp_launch = (int4*)c_tmp_lazy.data_ptr();
    }

    // avoid ">>>" being formatted to "> > >"
    // clang-format off
    kernel<<<blocks, num_threads, max_shared_mem_new, stream>>>(
        A_launch, B_ptr, C_ptr, c_tmp_launch, bias_ptr, a_s_ptr, b_s_ptr, g_s_ptr, zp_ptr,
        prob_m_split, prob_n, prob_k, lda_launch, locks, has_bias, part_use_atomic_add,
        fp32_reduce_eff, max_shared_mem_new);
    // clang-format on

    bool is_a_8bit = a_type.size_bits() == 8;
    A_ptr += prob_m_split * (lda / (is_a_8bit ? 16 : 8));
    a_s_ptr += prob_m_split;
    C_ptr += prob_m_split * (prob_n / 8);
    rest_m -= prob_m_split;
  }
}


}  // namespace MARLIN_NAMESPACE_NAME

static int rtx_sms(int dev) {
  static int cache[16] = {0};
  if (cache[dev] == 0) cudaDeviceGetAttribute(&cache[dev], cudaDevAttrMultiProcessorCount, dev);
  return cache[dev];
}

// a: [M, K] bf16 (row stride % 8 == 0); b_q_weight: Marlin-repacked uint4b8; b_scales: [K/128, N] fp16, Marlin-permuted;
// workspace: int32 locks (>= sms, zeroed). thread_k/thread_n/sms: -1 = Marlin's auto config.
at::Tensor gemm(const at::Tensor& a, const at::Tensor& b_q_weight, const at::Tensor& b_scales, at::Tensor& workspace,
                int64_t size_n, int64_t size_k, int64_t thread_k, int64_t thread_n, int64_t sms) {
#ifdef RTXOPT_F16IN_ONLY
  TORCH_CHECK(a.scalar_type() == at::kHalf || a.scalar_type() == at::kBFloat16, "rtxopt_marlin_v3: a must be fp16 or bf16");
#else
  TORCH_CHECK(a.scalar_type() == at::kBFloat16, "rtxopt_marlin: a must be bf16");
#endif
  TORCH_CHECK(b_scales.scalar_type() == at::kHalf, "rtxopt_marlin: scales must be fp16");
  TORCH_CHECK(a.dim() == 2 && a.size(1) == size_k && a.stride(1) == 1 && a.stride(0) % 8 == 0, "rtxopt_marlin: bad a");
  TORCH_CHECK(((uint64_t)a.data_ptr()) % 16 == 0, "rtxopt_marlin: a not 16B aligned");
  TORCH_CHECK(b_q_weight.is_contiguous() && b_scales.is_contiguous(), "rtxopt_marlin: weights not contiguous");
  TORCH_CHECK(b_scales.dim() == 2 && b_scales.size(1) == size_n && size_k == b_scales.size(0) * 128,
              "rtxopt_marlin: group size must be 128");
  TORCH_CHECK(size_k / 16 == b_q_weight.size(0) && (b_q_weight.size(1) / 16) * 8 == size_n, "rtxopt_marlin: bad b");
  const int dev = a.get_device();
  const c10::cuda::CUDAGuard guard(a.device());
  int nsms = sms > 0 ? (int)sms : rtx_sms(dev);
  TORCH_CHECK(workspace.numel() >= nsms, "rtxopt_marlin: workspace too small");
  const int64_t size_m = a.size(0);
  auto c = at::empty({size_m, size_n}, a.options().dtype(at::kBFloat16));
  if (size_m == 0) return c;
  auto stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const void* a_ptr = a.data_ptr();
  int a_lda = (int)a.stride(0);
#ifdef RTXOPT_F16IN_ONLY
  at::Tensor a_cast;
  if (a.scalar_type() == at::kBFloat16) {
    a_cast = at::empty({size_m, size_k}, a.options().dtype(at::kHalf));
    int k_vec8 = (int)(size_k / 8);
    int lda_vec8 = a_lda / 8;
    int total_v8 = (int)size_m * k_vec8;
    int cblocks = (total_v8 + 255) / 256;
    MARLIN_NAMESPACE_NAME::bf16_to_f16_sat_2d_vec8<<<cblocks, 256, 0, stream>>>(
        (const uint4*)a_ptr, (uint4*)a_cast.data_ptr(), (int)size_m, k_vec8, lda_vec8);
    a_ptr = a_cast.data_ptr();
    a_lda = (int)size_k;
  }
  void* c_tmp_ptr = nullptr;
#else
  int max_m_block_size = std::min<int64_t>((size_m + 15) / 16 * 16, 64);
  auto c_tmp = at::empty({(int64_t)nsms * max_m_block_size * MARLIN_NAMESPACE_NAME::max_thread_n},
                         a.options().dtype(at::kFloat));
  void* c_tmp_ptr = c_tmp.data_ptr();
#endif
  auto empty_f = at::empty({0}, a.options().dtype(at::kFloat));
  auto empty_h = at::empty({0}, a.options().dtype(at::kHalf));
  MARLIN_NAMESPACE_NAME::marlin_mm(
      a_ptr, b_q_weight.data_ptr(), c.data_ptr(), c_tmp_ptr, empty_h.data_ptr(),
      empty_f.data_ptr(), b_scales.data_ptr(), empty_f.data_ptr(), empty_h.data_ptr(), (int)size_m, (int)size_n,
      (int)size_k, a_lda, workspace.data_ptr(), vllm::kFloat16, vllm::kU4B8, vllm::kFloat16,
      vllm::kFloat16, /*has_bias=*/false, /*has_zp=*/false, (int)(size_k / 128), 128, dev,
      stream, (int)thread_k, (int)thread_n, nsms,
      /*use_atomic_add=*/false, /*use_fp32_reduce=*/true, /*is_zp_float=*/false);
  return c;
}

TORCH_LIBRARY(RTXOPT_LIB, m) {
  m.def("gemm(Tensor a, Tensor b_q_weight, Tensor b_scales, Tensor workspace, int size_n, int size_k, "
        "int thread_k=-1, int thread_n=-1, int sms=-1) -> Tensor");
}
TORCH_LIBRARY_IMPL(RTXOPT_LIB, CUDA, m) { m.impl("gemm", &gemm); }
