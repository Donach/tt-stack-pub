// sm_86, one KV head, four query tokens, six query heads per token.
// Build: nvcc -O3 -std=c++17 -arch=sm_86 --cudart shared -Xcompiler -fPIC \
//          -shared -Xptxas=-v fastdeq_native.cu -o libfastdeq_native.so
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>
#include <type_traits>

namespace {

using u32 = uint32_t;
using u16 = uint16_t;
using u8 = uint8_t;
constexpr int kRows = 24;
constexpr int kDims = 256;
constexpr int kWarps = 4;
constexpr int kKeys = 64;
constexpr int kWorkspaceRows = 32;

struct Tile {
    uint4 k[kKeys][16];                // Swizzle 16-byte segments by key.
    uint4 v[2][kKeys][8];
    uint4 exp[2][kKeys];
    uint4 vbf[kWarps][16][8];          // Decoded transpose scratch, private to warp.
    uint4 p[kKeys][3];                 // 3 groups of 8 bf16 probabilities.
    float maximum[kWarps][kRows];
    float sum[kWarps][kRows];
};
static_assert(sizeof(Tile) <= 48 * 1024);

__device__ __forceinline__ void copy16(void* dst, const void* src, bool valid) {
    auto addr = static_cast<u32>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(addr), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

// Each warp covers 16 aligned keys, so a warp stays inside one physical page.
// Strides (including physical page padding) come from the deployed cache view.
template<int Page>
__device__ __forceinline__ void prefetch(Tile& s, const u8* cache, const int* bt,
        int tile_start, int end, int runtime_page, int64_t block_stride,
        int token_stride, int bank, int warp, int lane) {
    const int page = Page ? Page : runtime_page;
    const int first = tile_start + 16 * warp;
    const bool present = first < end;
    const int logical = first / page;
    const int block = present ? bt[logical] : 0;
    const u8* base = cache + static_cast<int64_t>(block) * block_stride +
                     (present ? (first - logical * page) * token_stride : 0);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = 2 * i + (lane >> 4), seg = lane & 15;
        const bool valid = first + row < end;
        const u8* src = valid ? base + row * token_stride + seg * 16 : cache;
        copy16(&s.k[warp * 16 + row][seg ^ (row & 7)], src, valid);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = 4 * i + (lane >> 3), seg = lane & 7;
        const bool valid = first + row < end;
        const u8* src = valid ? base + row * token_stride + 256 + seg * 16 : cache;
        copy16(&s.v[bank][warp * 16 + row][seg ^ (row & 7)], src, valid);
    }
    if (lane < 16) {
        const bool valid = first + lane < end;
        copy16(&s.exp[bank][warp * 16 + lane],
               valid ? base + lane * token_stride + 384 : cache, valid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ u32 kpair(u32 bytes) {
    u32 value, sign, mag;
    // Same finite e4m3fn re-bias, subnormals and signed zero as attn_splitkv.py.
    asm("prmt.b32 %0,%1,0,0x1404;" : "=r"(value) : "r"(bytes));
    sign = value & 0x80008000u;
    mag = (value & 0x7f007f00u) >> 4;
    value = sign | mag;
    asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(value)
        : "r"(value), "r"(0x7b807b80u), "r"(0x80008000u));
    return value;
}

struct AFrag { u32 x[4]; };
struct BFrag { u32 x[2]; };
struct Acc { float x[4]; };

__device__ __forceinline__ void mma(Acc& d, const AFrag& a, const BFrag& b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d.x[0]), "+f"(d.x[1]), "+f"(d.x[2]), "+f"(d.x[3])
        : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]),
          "r"(b.x[0]), "r"(b.x[1]));
}

__device__ __forceinline__ BFrag load_q(const u16* q, int tile, int lane) {
    const u16* p = q + 16 * tile + 2 * (lane & 3);
    return {{*reinterpret_cast<const u32*>(p), *reinterpret_cast<const u32*>(p + 8)}};
}

__device__ __forceinline__ AFrag load_k(const Tile& s, int warp, int lane, int tile) {
    const int row = 16 * warp + (lane >> 2);
    const int seg = tile ^ (row & 7);
    const int pair = lane & 3;
    const auto* lo = reinterpret_cast<const u16*>(&s.k[row][seg]);
    const auto* hi = reinterpret_cast<const u16*>(&s.k[row + 8][seg]);
    return {{kpair(lo[pair]), kpair(hi[pair]), kpair(lo[pair+4]), kpair(hi[pair+4])}};
}

__device__ __forceinline__ uint4 unpack_v(u32 raw, u32 eb) {
    const u32 scale = static_cast<u32>(max(static_cast<int>(eb) - 2, 0)) * 0x00800080u;
    u32 p[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const u32 pair = raw >> (4 * j);
        u32 value = (pair & 0x00070007u) | 0x43004300u;    // bf16(128 + magnitude)
        asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(value)
            : "r"(value), "r"(0x3f803f80u), "r"(0xc300c300u));
        asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(value)
            : "r"(value), "r"(scale), "r"(0u));
        p[j] = value ^ ((pair << 12) & 0x80008000u);
    }
    return make_uint4(__byte_perm(p[0], p[1], 0x5410), __byte_perm(p[2], p[3], 0x5410),
                      __byte_perm(p[0], p[1], 0x7632), __byte_perm(p[2], p[3], 0x7632));
}

__device__ __forceinline__ AFrag vfrag(const Tile& s, int warp, int lane, int slice) {
    // Source is [key][d]. Transpose four 8x8 matrices into the A fragment of V^T.
    int quad = lane >> 3;
    int row = (lane & 7) + 8 * (quad >> 1);
    int segment = 2 * slice + (quad & 1);
    auto addr = static_cast<u32>(__cvta_generic_to_shared(&s.vbf[warp][row][segment ^ (row & 7)]));
    AFrag a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
        : "=r"(a.x[0]), "=r"(a.x[1]), "=r"(a.x[2]), "=r"(a.x[3]) : "r"(addr) : "memory");
    return a;
}

__device__ __forceinline__ BFrag pfrag(const Tile& s, int lane, int sub, int head_group) {
    int row = 16 * sub + (lane & 15);
    auto addr = static_cast<u32>(__cvta_generic_to_shared(&s.p[row][head_group]));
    BFrag b;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];"
                 : "=r"(b.x[0]), "=r"(b.x[1]) : "r"(addr) : "memory");
    return b;
}

__device__ __forceinline__ float pow2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ u32 bf_pair(float lo, float hi) {
    u32 result;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(result) : "f"(hi), "f"(lo));
    return result;
}

template<int Page>
__global__ __launch_bounds__(128, 2) void fastdeq_split(const u16* __restrict__ q,
        const u8* __restrict__ cache, const int* __restrict__ blocks, const int* __restrict__ seq,
        float* __restrict__ wo, float* __restrict__ wml, int64_t qt, int64_t qh,
        int64_t block_stride, int token_stride, int bt_stride, int page, float scale,
        int nsplit, int min_chunk) {
    __shared__ Tile s;
    const int b = blockIdx.x, sp = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int L = seq[b];
    const int ns = min(max((L + min_chunk - 1) / min_chunk, 1), nsplit);
    if (sp >= ns) return;
    const int chunk = ((L + ns * kKeys - 1) / (ns * kKeys)) * kKeys;
    const int start = sp * chunk, end = min(start + chunk, L);
    const int* bt = blocks + static_cast<int64_t>(b) * bt_stride;
    if (start < end)
        prefetch<Page>(s, cache, bt, start, end, page, block_stride, token_stride, 0, warp, lane);

    BFrag Q[16][3];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int row = g * 8 + (lane >> 2);
        const u16* qr = q + (b * 4 + row / 6) * qt + (row % 6) * qh;
        #pragma unroll
        for (int k = 0; k < 16; ++k)
            Q[k][g] = load_q(qr, k, lane);
    }

    Acc O[4][3] = {};
    float m[3][2], l[3][2] = {};
    #pragma unroll
    for (int g = 0; g < 3; ++g) m[g][0] = m[g][1] = -CUDART_INF_F;
    int bank = 0;
    for (int pos = start; pos < end; pos += kKeys, bank ^= 1) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        Acc S[3] = {};
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            AFrag a = load_k(s, warp, lane, k);
            #pragma unroll
            for (int g = 0; g < 3; ++g) mma(S[g], a, Q[k][g]);
        }
        // Each lane owns two heads at two positions. XOR 4/8/16 reduces the 16 keys.
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int head = 8*g + 2*(lane & 3) + h;
                const int limit = min(end - 1, L - 4 + head/6);
                const int key = pos + 16*warp + (lane >> 2);
                float& a = S[g].x[h];
                float& c = S[g].x[2+h];
                a = key <= limit ? a * scale : -CUDART_INF_F;
                c = key+8 <= limit ? c * scale : -CUDART_INF_F;
                float mx = fmaxf(a, c);
                #pragma unroll
                for (int x = 4; x <= 16; x *= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, x));
                if (lane < 4) s.maximum[warp][head] = mx;
            }
        }
        __syncthreads();
        if (pos + kKeys < end)
            prefetch<Page>(s, cache, bt, pos + kKeys, end, page, block_stride, token_stride,
                           bank ^ 1, warp, lane);
        float alpha[3][2];
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int head = 8*g + 2*(lane & 3) + h;
                float mx = m[g][h];
                #pragma unroll
                for (int w = 0; w < 4; ++w) mx = fmaxf(mx, s.maximum[w][head]);
                float used = mx == -CUDART_INF_F ? 0.f : mx;
                alpha[g][h] = pow2(m[g][h] - used);
                m[g][h] = mx;
                float& a = S[g].x[h];
                float& c = S[g].x[2+h];
                a = pow2(a - used);
                c = pow2(c - used);
                float sum = a + c;
                #pragma unroll
                for (int x = 4; x <= 16; x *= 2) sum += __shfl_xor_sync(0xffffffff, sum, x);
                if (lane < 4) s.sum[warp][head] = sum;
            }
            const int row = 16*warp + (lane >> 2);
            reinterpret_cast<u32*>(&s.p[row][g])[lane & 3] = bf_pair(S[g].x[0], S[g].x[1]);
            reinterpret_cast<u32*>(&s.p[row+8][g])[lane & 3] = bf_pair(S[g].x[2], S[g].x[3]);
        }
        __syncthreads();
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int head = 8*g + 2*(lane & 3) + h;
                float sum = 0.f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) sum += s.sum[w][head];
                l[g][h] = l[g][h] * alpha[g][h] + sum;
            }
        }
        #pragma unroll
        for (int d = 0; d < 4; ++d)
            #pragma unroll
            for (int g = 0; g < 3; ++g)
                #pragma unroll
                for (int j = 0; j < 4; ++j) O[d][g].x[j] *= alpha[g][j & 1];

        #pragma unroll 1
        for (int sub = 0; sub < 4; ++sub) {
            const int local = lane >> 1, key = 16 * sub + local;
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                const int segment = (2 * warp + (d >> 1)) ^ (key & 7);
                const auto* words = reinterpret_cast<const u32*>(&s.v[bank][key][segment]);
                const u32 raw = words[2 * (d & 1) + (lane & 1)];
                const u32 eb = reinterpret_cast<const u8*>(&s.exp[bank][key])[4 * warp + d];
                const int off = (2 * d + (lane & 1)) ^ (local & 7);
                s.vbf[warp][local][off] = unpack_v(raw, eb);
            }
            __syncwarp();
            BFrag P[3];
            #pragma unroll
            for (int g = 0; g < 3; ++g) P[g] = pfrag(s, lane, sub, g);
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                AFrag a = vfrag(s, warp, lane, d);
                #pragma unroll
                for (int g = 0; g < 3; ++g) mma(O[d][g], a, P[g]);
            }
            __syncwarp();
        }
    }

    const int part = b * nsplit + sp;
    float* rows = wo + static_cast<int64_t>(part) * kWorkspaceRows * kDims;
    float* ml = wml + static_cast<int64_t>(part) * (2 * kWorkspaceRows);
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int head = 8*g + 2*(lane & 3) + h;
            if (warp == 0 && lane < 4) {
                ml[head] = m[g][h];
                ml[kWorkspaceRows + head] = l[g][h];
            }
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                int dim = 64*warp + 16*d + (lane >> 2);
                rows[head*kDims + dim] = O[d][g].x[h];
                rows[head*kDims + dim + 8] = O[d][g].x[2+h];
            }
        }
    }
}

}  // namespace

// Any batch 1..8 (RTXOPT_K8V4_FASTDEQ_ALL); blockIdx.x is the request, nothing else depends on the batch.
extern "C" int fastdeq_launch_n(int batch, const void* q, const void* cache, const int* bt,
        const int* seq, float* wo, float* wml, int64_t qt, int64_t qh,
        int64_t block_stride, int token_stride, int bt_stride, int page, float scale,
        int nsplit, int min_chunk, cudaStream_t stream) {
    if (batch < 1 || batch > 8) return static_cast<int>(cudaErrorInvalidValue);
    const dim3 grid(batch, nsplit);
    auto launch = [&](auto page_tag) {
        fastdeq_split<decltype(page_tag)::value><<<grid, 128, 0, stream>>>(
            static_cast<const u16*>(q), static_cast<const u8*>(cache), bt, seq, wo, wml,
            qt, qh, block_stride, token_stride, bt_stride, page, scale, nsplit, min_chunk);
    };
    if (page == 1072) launch(std::integral_constant<int, 1072>{});
    else if (page == 64) launch(std::integral_constant<int, 64>{});
    else launch(std::integral_constant<int, 0>{});
    return static_cast<int>(cudaGetLastError());
}

extern "C" int fastdeq_launch(const void* q, const void* cache, const int* bt,
        const int* seq, float* wo, float* wml, int64_t qt, int64_t qh,
        int64_t block_stride, int token_stride, int bt_stride, int page, float scale,
        int nsplit, int min_chunk, cudaStream_t stream) {
    return fastdeq_launch_n(8, q, cache, bt, seq, wo, wml, qt, qh, block_stride, token_stride,
                            bt_stride, page, scale, nsplit, min_chunk, stream);
}


// --- RTXOPT_K8V4_FASTDEQ_F16=1: sm_86 FP16-acc QK+PV split-KV (q=4 and q=1, ws_r=32) ---
#include <cuda_fp16.h>
namespace fastdeq_f16_ns {

using u32 = uint32_t;
using u16 = uint16_t;
using u8 = uint8_t;
constexpr int kRows = 24;
constexpr int kDims = 256;
constexpr int kWarps = 4;
constexpr int kKeys = 64;
constexpr int kWorkspaceRows = 32;

struct Tile {
    uint4 k[kKeys][16];
    uint4 v[2][kKeys][8];
    uint4 exp[2][kKeys];
    uint4 vbf[kWarps][16][8];
    uint4 p[kKeys][3];
    float maximum[kWarps][kRows];
    float sum[kWarps][kRows];
};
static_assert(sizeof(Tile) <= 48 * 1024);

__device__ __forceinline__ void copy16(void* dst, const void* src, bool valid) {
    auto addr = static_cast<u32>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(addr), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

template<int Page>
__device__ __forceinline__ void prefetch(Tile& s, const u8* cache, const int* bt,
        int tile_start, int end, int runtime_page, int64_t block_stride,
        int token_stride, int bank, int warp, int lane) {
    const int page = Page ? Page : runtime_page;
    const int first = tile_start + 16 * warp;
    const bool present = first < end;
    const int logical = first / page;
    const int block = present ? bt[logical] : 0;
    const u8* base = cache + static_cast<int64_t>(block) * block_stride +
                     (present ? (first - logical * page) * token_stride : 0);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = 2 * i + (lane >> 4), seg = lane & 15;
        const bool valid = first + row < end;
        const u8* src = valid ? base + row * token_stride + seg * 16 : cache;
        copy16(&s.k[warp * 16 + row][seg ^ (row & 7)], src, valid);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = 4 * i + (lane >> 3), seg = lane & 7;
        const bool valid = first + row < end;
        const u8* src = valid ? base + row * token_stride + 256 + seg * 16 : cache;
        copy16(&s.v[bank][warp * 16 + row][seg ^ (row & 7)], src, valid);
    }
    if (lane < 16) {
        const bool valid = first + lane < end;
        copy16(&s.exp[bank][warp * 16 + lane],
               valid ? base + lane * token_stride + 384 : cache, valid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ u32 kpair_bf16(u32 bytes) {
    u32 value, sign, mag;
    asm("prmt.b32 %0,%1,0,0x1404;" : "=r"(value) : "r"(bytes));
    sign = value & 0x80008000u;
    mag = (value & 0x7f007f00u) >> 4;
    value = sign | mag;
    asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(value) : "r"(value), "r"(0x7b807b80u), "r"(0x80008000u));
    return value;
}

__device__ __forceinline__ u32 kpair_f16(u32 bytes) {
    u32 value, sign, mag;
    asm("prmt.b32 %0,%1,0,0x1404;" : "=r"(value) : "r"(bytes));
    sign = value & 0x80008000u;
    mag = (value & 0x7f007f00u) >> 1;
    value = sign | mag;
    asm("fma.rn.f16x2 %0,%1,%2,%3;" : "=r"(value) : "r"(value), "r"(0x5c005c00u), "r"(0x80008000u));
    return value;
}

struct AFrag { u32 x[4]; };
struct BFrag { u32 x[2]; };
struct Acc { float x[4]; };
struct AccH { u32 x[2]; };

__device__ __forceinline__ void mma_bf16_f32(Acc& d, const AFrag& a, const BFrag& b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d.x[0]), "+f"(d.x[1]), "+f"(d.x[2]), "+f"(d.x[3])
        : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b.x[0]), "r"(b.x[1]));
}

__device__ __forceinline__ void mma_f16_f16(AccH& d, const AFrag& a, const BFrag& b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
        : "+r"(d.x[0]), "+r"(d.x[1])
        : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b.x[0]), "r"(b.x[1]));
}

__device__ __forceinline__ u32 bf16x2_to_f16x2(u32 v) {
    float lo = fminf(fmaxf(__uint_as_float(v << 16), -65504.f), 65504.f);
    float hi = fminf(fmaxf(__uint_as_float(v & 0xffff0000u), -65504.f), 65504.f);
    u32 r;
    asm("cvt.rn.f16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ BFrag load_q_bf16(const u16* q, int tile, int lane) {
    const u16* p = q + 16 * tile + 2 * (lane & 3);
    return {{*reinterpret_cast<const u32*>(p), *reinterpret_cast<const u32*>(p + 8)}};
}

__device__ __forceinline__ BFrag load_q_f16(const u16* q, int tile, int lane) {
    BFrag b = load_q_bf16(q, tile, lane);
    return {{bf16x2_to_f16x2(b.x[0]), bf16x2_to_f16x2(b.x[1])}};
}

template<bool UseF16>
__device__ __forceinline__ AFrag load_k(const Tile& s, int warp, int lane, int tile) {
    const int row = 16 * warp + (lane >> 2);
    const int seg = tile ^ (row & 7);
    const int pair = lane & 3;
    const auto* lo = reinterpret_cast<const u16*>(&s.k[row][seg]);
    const auto* hi = reinterpret_cast<const u16*>(&s.k[row + 8][seg]);
    if constexpr (UseF16)
        return {{kpair_f16(lo[pair]), kpair_f16(hi[pair]), kpair_f16(lo[pair+4]), kpair_f16(hi[pair+4])}};
    else
        return {{kpair_bf16(lo[pair]), kpair_bf16(hi[pair]), kpair_bf16(lo[pair+4]), kpair_bf16(hi[pair+4])}};
}

// Branchless 1-FMA bf16 unpack (exact for all eb <= 249, i.e., V <= 2^123!)
__device__ __forceinline__ uint4 unpack_v_bf16_branchless(u32 raw, u32 eb) {
    const int e = min(max(static_cast<int>(eb) - 2, 0), 247);
    const u32 scale = static_cast<u32>(e) * 0x00800080u;
    const u32 neg128 = e ? ((static_cast<u32>(e + 7) * 0x00800080u) | 0x80008000u) : 0u;
    u32 p[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const u32 pair = raw >> (4 * j);
        u32 value = (pair & 0x00070007u) | 0x43004300u;
        asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(value) : "r"(value), "r"(scale), "r"(neg128));
        p[j] = value ^ ((pair << 12) & 0x80008000u);
    }
    return make_uint4(__byte_perm(p[0], p[1], 0x5410), __byte_perm(p[2], p[3], 0x5410),
                      __byte_perm(p[0], p[1], 0x7632), __byte_perm(p[2], p[3], 0x7632));
}

// Branchless 2-op fp16 unpack (exact across full normal range eb in [111..140], scaled by 2^+4)
__device__ __forceinline__ uint4 unpack_v_f16_branchless(u32 raw, u32 eb) {
    const int e16 = min(max(static_cast<int>(eb) - 110, 0), 30);
    const u32 scale = static_cast<u32>(e16) * 0x04000400u;
    u32 p[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const u32 pair = raw >> (4 * j);
        u32 value = (pair & 0x00070007u) | 0x64006400u;
        asm("fma.rn.f16x2 %0,%1,%2,%3;" : "=r"(value) : "r"(value), "r"(0x3c003c00u), "r"(0xe400e400u));
        asm("mul.rn.f16x2 %0,%1,%2;" : "=r"(value) : "r"(value), "r"(scale));
        p[j] = value ^ ((pair << 12) & 0x80008000u);
    }
    return make_uint4(__byte_perm(p[0], p[1], 0x5410), __byte_perm(p[2], p[3], 0x5410),
                      __byte_perm(p[0], p[1], 0x7632), __byte_perm(p[2], p[3], 0x7632));
}

// Branchless 1-FMA fp16 unpack (scaled by 2^0 -> e16 = eb - 114, 1-FMA valid for eb <= 134 i.e. V <= 224!)
__device__ __forceinline__ uint4 unpack_v_f16_1fma(u32 raw, u32 eb) {
    const int e16 = min(max(static_cast<int>(eb) - 114, 0), 20);
    const u32 scale = static_cast<u32>(e16) * 0x04000400u;
    const u32 neg1024 = e16 ? ((static_cast<u32>(e16 + 10) * 0x04000400u) | 0x80008000u) : 0u;
    u32 p[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const u32 pair = raw >> (4 * j);
        u32 value = (pair & 0x00070007u) | 0x64006400u;
        asm("fma.rn.f16x2 %0,%1,%2,%3;" : "=r"(value) : "r"(value), "r"(scale), "r"(neg1024));
        p[j] = value ^ ((pair << 12) & 0x80008000u);
    }
    return make_uint4(__byte_perm(p[0], p[1], 0x5410), __byte_perm(p[2], p[3], 0x5410),
                      __byte_perm(p[0], p[1], 0x7632), __byte_perm(p[2], p[3], 0x7632));
}

__device__ __forceinline__ AFrag vfrag(const Tile& s, int warp, int lane, int slice) {
    int quad = lane >> 3;
    int row = (lane & 7) + 8 * (quad >> 1);
    int segment = 2 * slice + (quad & 1);
    auto addr = static_cast<u32>(__cvta_generic_to_shared(&s.vbf[warp][row][segment ^ (row & 7)]));
    AFrag a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
        : "=r"(a.x[0]), "=r"(a.x[1]), "=r"(a.x[2]), "=r"(a.x[3]) : "r"(addr) : "memory");
    return a;
}

__device__ __forceinline__ BFrag pfrag(const Tile& s, int lane, int sub, int head_group) {
    int row = 16 * sub + (lane & 15);
    auto addr = static_cast<u32>(__cvta_generic_to_shared(&s.p[row][head_group]));
    BFrag b;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];"
                 : "=r"(b.x[0]), "=r"(b.x[1]) : "r"(addr) : "memory");
    return b;
}

__device__ __forceinline__ float pow2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ u32 bf_pair(float lo, float hi) {
    u32 r; asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ u32 f16_pair(float lo, float hi) {
    u32 r; asm("cvt.rn.f16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}

// Mode: 0=exact f32+1fma, 1=f16qk+f32pv+1fma, 2=f16qk+f16pv_2op, 3=f16qk+f16pv_1fma
template<int Page, int Mode>
__global__ __launch_bounds__(128, 2) void fastdeq_v3_split(const u16* __restrict__ q,
        const u8* __restrict__ cache, const int* __restrict__ blocks, const int* __restrict__ seq,
        float* __restrict__ wo, float* __restrict__ wml, int64_t qt, int64_t qh,
        int64_t block_stride, int token_stride, int bt_stride, int page, float scale,
        int nsplit, int min_chunk) {
    constexpr bool F16QK = (Mode >= 1);
    constexpr bool F16PV = (Mode >= 2);
    __shared__ Tile s;
    const int b = blockIdx.x, sp = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int L = seq[b];
    const int ns = min(max((L + min_chunk - 1) / min_chunk, 1), nsplit);
    if (sp >= ns) return;
    const int chunk = ((L + ns * kKeys - 1) / (ns * kKeys)) * kKeys;
    const int start = sp * chunk, end = min(start + chunk, L);
    const int* bt = blocks + static_cast<int64_t>(b) * bt_stride;
    if (start < end)
        prefetch<Page>(s, cache, bt, start, end, page, block_stride, token_stride, 0, warp, lane);

    BFrag Q[16][3];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int row = g * 8 + (lane >> 2);
        const u16* qr = q + (b * 4 + row / 6) * qt + (row % 6) * qh;
        #pragma unroll
        for (int k = 0; k < 16; ++k)
            Q[k][g] = F16QK ? load_q_f16(qr, k, lane) : load_q_bf16(qr, k, lane);
    }

    Acc O[4][3] = {};
    float m[3][2], l[3][2] = {};
    #pragma unroll
    for (int g = 0; g < 3; ++g) m[g][0] = m[g][1] = -CUDART_INF_F;
    int bank = 0;
    for (int pos = start; pos < end; pos += kKeys, bank ^= 1) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        Acc S[3] = {};
        if constexpr (F16QK) {
            AccH Sh[3] = {};
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                AFrag a = load_k<true>(s, warp, lane, k);
                #pragma unroll
                for (int g = 0; g < 3; ++g) mma_f16_f16(Sh[g], a, Q[k][g]);
            }
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&Sh[g].x[0]));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&Sh[g].x[1]));
                S[g].x[0] = f0.x; S[g].x[1] = f0.y; S[g].x[2] = f1.x; S[g].x[3] = f1.y;
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                AFrag a = load_k<false>(s, warp, lane, k);
                #pragma unroll
                for (int g = 0; g < 3; ++g) mma_bf16_f32(S[g], a, Q[k][g]);
            }
        }
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int head = 8*g + 2*(lane & 3) + h;
                const int limit = min(end - 1, L - 4 + head/6);
                const int key = pos + 16*warp + (lane >> 2);
                float& a = S[g].x[h];
                float& c = S[g].x[2+h];
                a = key <= limit ? a * scale : -CUDART_INF_F;
                c = key+8 <= limit ? c * scale : -CUDART_INF_F;
                float mx = fmaxf(a, c);
                #pragma unroll
                for (int x = 4; x <= 16; x *= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, x));
                if (lane < 4) s.maximum[warp][head] = mx;
            }
        }
        __syncthreads();
        if (pos + kKeys < end)
            prefetch<Page>(s, cache, bt, pos + kKeys, end, page, block_stride, token_stride,
                           bank ^ 1, warp, lane);
        float alpha[3][2];
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int head = 8*g + 2*(lane & 3) + h;
                float mx = m[g][h];
                #pragma unroll
                for (int w = 0; w < 4; ++w) mx = fmaxf(mx, s.maximum[w][head]);
                float used = mx == -CUDART_INF_F ? 0.f : mx;
                alpha[g][h] = pow2(m[g][h] - used);
                m[g][h] = mx;
                float& a = S[g].x[h];
                float& c = S[g].x[2+h];
                a = pow2(a - used);
                c = pow2(c - used);
                float sum = a + c;
                #pragma unroll
                for (int x = 4; x <= 16; x *= 2) sum += __shfl_xor_sync(0xffffffff, sum, x);
                if (lane < 4) s.sum[warp][head] = sum;
            }
            const int row = 16*warp + (lane >> 2);
            if constexpr (F16PV) {
                reinterpret_cast<u32*>(&s.p[row][g])[lane & 3] = f16_pair(S[g].x[0], S[g].x[1]);
                reinterpret_cast<u32*>(&s.p[row+8][g])[lane & 3] = f16_pair(S[g].x[2], S[g].x[3]);
            } else {
                reinterpret_cast<u32*>(&s.p[row][g])[lane & 3] = bf_pair(S[g].x[0], S[g].x[1]);
                reinterpret_cast<u32*>(&s.p[row+8][g])[lane & 3] = bf_pair(S[g].x[2], S[g].x[3]);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int head = 8*g + 2*(lane & 3) + h;
                float sum = 0.f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) sum += s.sum[w][head];
                l[g][h] = l[g][h] * alpha[g][h] + sum;
            }
        }
        #pragma unroll
        for (int d = 0; d < 4; ++d)
            #pragma unroll
            for (int g = 0; g < 3; ++g)
                #pragma unroll
                for (int j = 0; j < 4; ++j) O[d][g].x[j] *= alpha[g][j & 1];

        if constexpr (F16PV) {
            AccH Ot[4][3] = {};
            #pragma unroll 1
            for (int sub = 0; sub < 4; ++sub) {
                const int local = lane >> 1, key = 16 * sub + local;
                #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    const int segment = (2 * warp + (d >> 1)) ^ (key & 7);
                    const auto* words = reinterpret_cast<const u32*>(&s.v[bank][key][segment]);
                    const u32 raw = words[2 * (d & 1) + (lane & 1)];
                    const u32 eb = reinterpret_cast<const u8*>(&s.exp[bank][key])[4 * warp + d];
                    const int off = (2 * d + (lane & 1)) ^ (local & 7);
                    s.vbf[warp][local][off] = (Mode == 3) ? unpack_v_f16_1fma(raw, eb) : unpack_v_f16_branchless(raw, eb);
                }
                __syncwarp();
                BFrag P[3];
                #pragma unroll
                for (int g = 0; g < 3; ++g) P[g] = pfrag(s, lane, sub, g);
                #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    AFrag a = vfrag(s, warp, lane, d);
                    #pragma unroll
                    for (int g = 0; g < 3; ++g) mma_f16_f16(Ot[d][g], a, P[g]);
                }
                __syncwarp();
            }
            constexpr float kUnscale = (Mode == 3) ? 1.0f : (1.0f / 16.0f);
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&Ot[d][g].x[0]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&Ot[d][g].x[1]));
                    O[d][g].x[0] += f0.x * kUnscale;
                    O[d][g].x[1] += f0.y * kUnscale;
                    O[d][g].x[2] += f1.x * kUnscale;
                    O[d][g].x[3] += f1.y * kUnscale;
                }
            }
        } else {
            #pragma unroll 1
            for (int sub = 0; sub < 4; ++sub) {
                const int local = lane >> 1, key = 16 * sub + local;
                #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    const int segment = (2 * warp + (d >> 1)) ^ (key & 7);
                    const auto* words = reinterpret_cast<const u32*>(&s.v[bank][key][segment]);
                    const u32 raw = words[2 * (d & 1) + (lane & 1)];
                    const u32 eb = reinterpret_cast<const u8*>(&s.exp[bank][key])[4 * warp + d];
                    const int off = (2 * d + (lane & 1)) ^ (local & 7);
                    s.vbf[warp][local][off] = unpack_v_bf16_branchless(raw, eb);
                }
                __syncwarp();
                BFrag P[3];
                #pragma unroll
                for (int g = 0; g < 3; ++g) P[g] = pfrag(s, lane, sub, g);
                #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    AFrag a = vfrag(s, warp, lane, d);
                    #pragma unroll
                    for (int g = 0; g < 3; ++g) mma_bf16_f32(O[d][g], a, P[g]);
                }
                __syncwarp();
            }
        }
    }

    const int part = b * nsplit + sp;
    float* rows = wo + static_cast<int64_t>(part) * kWorkspaceRows * kDims;
    float* ml = wml + static_cast<int64_t>(part) * (2 * kWorkspaceRows);
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int head = 8*g + 2*(lane & 3) + h;
            if (warp == 0 && lane < 4) {
                ml[head] = m[g][h];
                ml[kWorkspaceRows + head] = l[g][h];
            }
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                int dim = 64*warp + 16*d + (lane >> 2);
                rows[head*kDims + dim] = O[d][g].x[h];
                rows[head*kDims + dim + 8] = O[d][g].x[2+h];
            }
        }
    }
}

template<int Mode>
int launch_v3(int batch, const void* q, const void* cache, const int* bt, const int* seq,
              float* wo, float* wml, int64_t qt, int64_t qh, int64_t block_stride,
              int token_stride, int bt_stride, int page, float scale, int nsplit, int min_chunk,
              cudaStream_t stream) {
    if (batch < 1 || batch > 8) return static_cast<int>(cudaErrorInvalidValue);
    const dim3 grid(batch, nsplit);
    if (page == 1072)
        fastdeq_v3_split<1072, Mode><<<grid, 128, 0, stream>>>(
            static_cast<const u16*>(q), static_cast<const u8*>(cache), bt, seq, wo, wml,
            qt, qh, block_stride, token_stride, bt_stride, page, scale, nsplit, min_chunk);
    else
        fastdeq_v3_split<0, Mode><<<grid, 128, 0, stream>>>(
            static_cast<const u16*>(q), static_cast<const u8*>(cache), bt, seq, wo, wml,
            qt, qh, block_stride, token_stride, bt_stride, page, scale, nsplit, min_chunk);
    return static_cast<int>(cudaGetLastError());
}



// Native q=1 split-KV kernel using FP16-acc QK + FP16-acc PV (matching v3_m2) and ws_r=32 (matching k8v4.py _sk.WS_ROWS).
template<int Page>
__global__ __launch_bounds__(128, 2) void fastdeq_v4_q1_split(
        const u16* __restrict__ q, const u8* __restrict__ cache, const int* __restrict__ blocks,
        const int* __restrict__ seq, float* __restrict__ wo, float* __restrict__ wml,
        int64_t qt, int64_t qh, int64_t block_stride, int token_stride, int bt_stride,
        int page, float scale, int nsplit, int min_chunk) {
    __shared__ Tile s;
    const int b = blockIdx.x, sp = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int L = seq[b];
    const int chunk = max(min_chunk, ((L + nsplit - 1) / nsplit + 63) & ~63);
    const int start = sp * chunk, end = min(start + chunk, L);
    const int* bt = blocks + static_cast<int64_t>(b) * bt_stride;
    if (start < end)
        prefetch<Page>(s, cache, bt, start, end, page, block_stride, token_stride, 0, warp, lane);

    BFrag Q[16];
    const int row = lane >> 2;  // 0..7 (only 0..5 valid)
    const u16* qr = q + b * qt + (row < 6 ? row : 0) * qh;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        if (row < 6) Q[k] = load_q_f16(qr, k, lane);
        else { Q[k].x[0] = 0; Q[k].x[1] = 0; }
    }

    Acc O[4] = {};
    float m[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l[2] = {0.f, 0.f};
    int bank = 0;
    for (int pos = start; pos < end; pos += kKeys, bank ^= 1) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        AccH Sh = {};
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            AFrag a = load_k<true>(s, warp, lane, k);
            mma_f16_f16(Sh, a, Q[k]);
        }
        Acc S;
        {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&Sh.x[0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&Sh.x[1]));
            S.x[0] = f0.x; S.x[1] = f0.y; S.x[2] = f1.x; S.x[3] = f1.y;
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int head = 2 * (lane & 3) + h;
            const int key = pos + 16 * warp + (lane >> 2);
            float& a = S.x[h];
            float& c = S.x[2 + h];
            a = (key < end && head < 6) ? a * scale : -CUDART_INF_F;
            c = (key + 8 < end && head < 6) ? c * scale : -CUDART_INF_F;
            float mx = fmaxf(a, c);
            #pragma unroll
            for (int x = 4; x <= 16; x *= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, x));
            if (lane < 4) s.maximum[warp][head] = mx;
        }
        __syncthreads();
        if (pos + kKeys < end)
            prefetch<Page>(s, cache, bt, pos + kKeys, end, page, block_stride, token_stride,
                           bank ^ 1, warp, lane);
        float alpha[2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int head = 2 * (lane & 3) + h;
            float mx = m[h];
            #pragma unroll
            for (int w = 0; w < 4; ++w) mx = fmaxf(mx, s.maximum[w][head]);
            float used = mx == -CUDART_INF_F ? 0.f : mx;
            alpha[h] = pow2(m[h] - used);
            m[h] = mx;
            float& a = S.x[h];
            float& c = S.x[2 + h];
            a = pow2(a - used);
            c = pow2(c - used);
            float sum = a + c;
            #pragma unroll
            for (int x = 4; x <= 16; x *= 2) sum += __shfl_xor_sync(0xffffffff, sum, x);
            if (lane < 4) s.sum[warp][head] = sum;
        }
        const int prow = 16 * warp + (lane >> 2);
        reinterpret_cast<u32*>(&s.p[prow][0])[lane & 3] = f16_pair(S.x[0], S.x[1]);
        reinterpret_cast<u32*>(&s.p[prow + 8][0])[lane & 3] = f16_pair(S.x[2], S.x[3]);
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int head = 2 * (lane & 3) + h;
            float sum = 0.f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) sum += s.sum[w][head];
            l[h] = l[h] * alpha[h] + sum;
        }
        #pragma unroll
        for (int d = 0; d < 4; ++d)
            #pragma unroll
            for (int j = 0; j < 4; ++j) O[d].x[j] *= alpha[j & 1];

        AccH Oh[4] = {};
        #pragma unroll 1
        for (int sub = 0; sub < 4; ++sub) {
            const int local = lane >> 1, key = 16 * sub + local;
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                const int segment = (2 * warp + (d >> 1)) ^ (key & 7);
                const auto* words = reinterpret_cast<const u32*>(&s.v[bank][key][segment]);
                const u32 raw = words[2 * (d & 1) + (lane & 1)];
                const u32 eb = reinterpret_cast<const u8*>(&s.exp[bank][key])[4 * warp + d];
                const int off = (2 * d + (lane & 1)) ^ (local & 7);
                s.vbf[warp][local][off] = unpack_v_f16_branchless(raw, eb);
            }
            __syncwarp();
            BFrag P = pfrag(s, lane, sub, 0);
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                AFrag a = vfrag(s, warp, lane, d);
                mma_f16_f16(Oh[d], a, P);
            }
            __syncwarp();
        }
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&Oh[d].x[0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&Oh[d].x[1]));
            O[d].x[0] += f0.x * 0.0625f; O[d].x[1] += f0.y * 0.0625f; O[d].x[2] += f1.x * 0.0625f; O[d].x[3] += f1.y * 0.0625f;
        }
    }
    const int part = b * nsplit + sp;
    float* rows = wo + static_cast<int64_t>(part) * kWorkspaceRows * kDims;
    float* ml = wml + static_cast<int64_t>(part) * (2 * kWorkspaceRows);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int head = 2 * (lane & 3) + h;
        if (head < 6) {
            if (warp == 0 && lane < 4) {
                ml[head] = m[h];
                ml[kWorkspaceRows + head] = l[h];
            }
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                int dim = 64 * warp + 16 * d + (lane >> 2);
                rows[head * kDims + dim] = O[d].x[h];
                rows[head * kDims + dim + 8] = O[d].x[2 + h];
            }
        }
    }
}



}  // namespace fastdeq_f16_ns

extern "C" int fastdeq_f16_q4(int batch, const void* q, const void* cache, const int* bt,
        const int* seq, float* wo, float* wml, int64_t qt, int64_t qh, int64_t block_stride,
        int token_stride, int bt_stride, int page, float scale, int nsplit, int min_chunk,
        cudaStream_t stream) {
    return fastdeq_f16_ns::launch_v3<2>(batch, q, cache, bt, seq, wo, wml, qt, qh, block_stride,
                                        token_stride, bt_stride, page, scale, nsplit, min_chunk, stream);
}

extern "C" int fastdeq_f16_q1(int batch, const void* q, const void* cache, const int* bt,
        const int* seq, float* wo, float* wml, int64_t qt, int64_t qh, int64_t block_stride,
        int token_stride, int bt_stride, int page, float scale, int nsplit, int min_chunk,
        cudaStream_t stream) {
    if (batch < 1 || batch > 8) return static_cast<int>(cudaErrorInvalidValue);
    const dim3 grid(batch, nsplit);
    if (page == 1072)
        fastdeq_f16_ns::fastdeq_v4_q1_split<1072><<<grid, 128, 0, stream>>>(
            static_cast<const fastdeq_f16_ns::u16*>(q), static_cast<const fastdeq_f16_ns::u8*>(cache),
            bt, seq, wo, wml, qt, qh, block_stride, token_stride, bt_stride, page, scale, nsplit, min_chunk);
    else
        fastdeq_f16_ns::fastdeq_v4_q1_split<0><<<grid, 128, 0, stream>>>(
            static_cast<const fastdeq_f16_ns::u16*>(q), static_cast<const fastdeq_f16_ns::u8*>(cache),
            bt, seq, wo, wml, qt, qh, block_stride, token_stride, bt_stride, page, scale, nsplit, min_chunk);
    return static_cast<int>(cudaGetLastError());
}
