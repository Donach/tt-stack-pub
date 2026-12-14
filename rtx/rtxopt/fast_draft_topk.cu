#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace {

__device__ __forceinline__ bool better(float v1, int i1, float v2, int i2) {
  return (v1 > v2) || (v1 == v2 && i1 < i2);
}

__device__ __forceinline__ void warp_reduce_max(float& v, int& idx) {
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    float ov = __shfl_down_sync(0xffffffffu, v, off);
    int oi = __shfl_down_sync(0xffffffffu, idx, off);
    if (better(ov, oi, v, idx)) {
      v = ov;
      idx = oi;
    }
  }
}

// Stage 1: grid=(B, n_chunks), block=256 (8 warps). Handles chunk_len <= 1024 (N <= 32768 with n_chunks=32).
__global__ void topk_stage1_bf16(
    const __nv_bfloat16* __restrict__ logits,
    float* __restrict__ cand_v,
    int* __restrict__ cand_i,
    int N, int stride_b, int K, int n_chunks) {
  const int b = blockIdx.x;
  const int c = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const int chunk_len = (N + n_chunks - 1) / n_chunks;
  const int start = c * chunk_len;
  const int end = min(start + chunk_len, N);
  const __nv_bfloat16* row = logits + static_cast<int64_t>(b) * stride_b;

  constexpr int MAX_PER_TH = 4;
  float vals[MAX_PER_TH];
  int idxs[MAX_PER_TH];
#pragma unroll
  for (int t = 0; t < MAX_PER_TH; ++t) {
    int p = start + tid + t * 256;
    if (p < end) {
      float fv = __bfloat162float(row[p]);
      vals[t] = isnan(fv) ? -INFINITY : fv;
      idxs[t] = p;
    } else {
      vals[t] = -INFINITY;
      idxs[t] = 0x7fffffff;
    }
  }

  __shared__ float sh_v[8];
  __shared__ int sh_i[8];
  __shared__ int sh_win;

  const int out_base = (b * n_chunks + c) * K;
  for (int j = 0; j < K; ++j) {
    float bv = vals[0];
    int bi = idxs[0];
#pragma unroll
    for (int t = 1; t < MAX_PER_TH; ++t) {
      if (better(vals[t], idxs[t], bv, bi)) {
        bv = vals[t];
        bi = idxs[t];
      }
    }
    warp_reduce_max(bv, bi);
    if (lane == 0) {
      sh_v[warp] = bv;
      sh_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
      float wv = (lane < 8) ? sh_v[lane] : -INFINITY;
      int wi = (lane < 8) ? sh_i[lane] : 0x7fffffff;
      warp_reduce_max(wv, wi);
      if (lane == 0) {
        cand_v[out_base + j] = wv;
        cand_i[out_base + j] = wi;
        sh_win = wi;
      }
    }
    __syncthreads();
    int win = sh_win;
#pragma unroll
    for (int t = 0; t < MAX_PER_TH; ++t) {
      if (idxs[t] == win) vals[t] = -INFINITY;
    }
  }
}

// Stage 2: grid=(B, 1), block=256 (8 warps). Handles M_cands = n_chunks * K <= 2048.
__global__ void topk_stage2_bf16(
    const float* __restrict__ cand_v,
    const int* __restrict__ cand_i,
    __nv_bfloat16* __restrict__ out_v,
    int64_t* __restrict__ out_i,
    int M_cands, int K) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const float* cv = cand_v + static_cast<int64_t>(b) * M_cands;
  const int* ci = cand_i + static_cast<int64_t>(b) * M_cands;

  constexpr int MAX_PER_TH = 8;
  float vals[MAX_PER_TH];
  int idxs[MAX_PER_TH];
#pragma unroll
  for (int t = 0; t < MAX_PER_TH; ++t) {
    int p = tid + t * 256;
    if (p < M_cands) {
      vals[t] = cv[p];
      idxs[t] = ci[p];
    } else {
      vals[t] = -INFINITY;
      idxs[t] = 0x7fffffff;
    }
  }

  __shared__ float sh_v[8];
  __shared__ int sh_i[8];
  __shared__ int sh_win;

  const int out_base = b * K;
  for (int j = 0; j < K; ++j) {
    float bv = vals[0];
    int bi = idxs[0];
#pragma unroll
    for (int t = 1; t < MAX_PER_TH; ++t) {
      if (better(vals[t], idxs[t], bv, bi)) {
        bv = vals[t];
        bi = idxs[t];
      }
    }
    warp_reduce_max(bv, bi);
    if (lane == 0) {
      sh_v[warp] = bv;
      sh_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
      float wv = (lane < 8) ? sh_v[lane] : -INFINITY;
      int wi = (lane < 8) ? sh_i[lane] : 0x7fffffff;
      warp_reduce_max(wv, wi);
      if (lane == 0) {
        out_v[out_base + j] = __float2bfloat16_rn(wv);
        out_i[out_base + j] = static_cast<int64_t>(wi);
        sh_win = wi;
      }
    }
    __syncthreads();
    int win = sh_win;
#pragma unroll
    for (int t = 0; t < MAX_PER_TH; ++t) {
      if (idxs[t] == win) vals[t] = -INFINITY;
    }
  }
}

}  // namespace

extern "C" int fast_topk_bf16(
    const void* logits, float* cand_v, int* cand_i,
    void* out_v, int64_t* out_i,
    int B, int N, int stride_b, int K, int n_chunks,
    void* stream_ptr) {
  if (B <= 0 || N <= 0 || K <= 0 || n_chunks <= 0) return -1;
  if ((N + n_chunks - 1) / n_chunks > 1024) return -2;
  if (n_chunks * K > 2048) return -3;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  topk_stage1_bf16<<<dim3(B, n_chunks), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(logits), cand_v, cand_i, N, stride_b, K, n_chunks);
  topk_stage2_bf16<<<dim3(B, 1), 256, 0, stream>>>(
      cand_v, cand_i, reinterpret_cast<__nv_bfloat16*>(out_v), out_i, n_chunks * K, K);
  return static_cast<int>(cudaGetLastError());
}
