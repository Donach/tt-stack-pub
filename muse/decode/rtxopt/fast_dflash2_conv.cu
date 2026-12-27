#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Native SM86 CUDA kernel for DFlash-2 2-tap grouped conv (zero-copy strided delta!).
__global__ void dflash2_grouped_conv_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ base,
    __nv_bfloat16* __restrict__ out,
    int num_rows,
    int num_channels,
    int x_stride_row,
    int delta_stride_row,
    int delta_stride_tap,
    int base_stride_tap,
    int block_size,
    int group_size
) {
    int c2 = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int row = blockIdx.y;
    if (c2 + 1 >= num_channels || row >= num_rows) return;

    int g = c2 / group_size;
    int pos = row % block_size;

    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x + (size_t)row * x_stride_row + c2);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(base + c2);
    float2 xv0 = __bfloat1622float2(*x2);
    float2 bv0 = __bfloat1622float2(*b0);
    float d0 = __bfloat162float(delta[(size_t)row * delta_stride_row + g]);

    float acc0 = (bv0.x + d0) * xv0.x;
    float acc1 = (bv0.y + d0) * xv0.y;

    if (pos >= 1) {
        const __nv_bfloat162* xm = reinterpret_cast<const __nv_bfloat162*>(x + (size_t)(row - 1) * x_stride_row + c2);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(base + base_stride_tap + c2);
        float2 xvm = __bfloat1622float2(*xm);
        float2 bv1 = __bfloat1622float2(*b1);
        float d1 = __bfloat162float(delta[(size_t)row * delta_stride_row + delta_stride_tap + g]);
        acc0 += (bv1.x + d1) * xvm.x;
        acc1 += (bv1.y + d1) * xvm.y;
    }

    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(out + (size_t)row * num_channels + c2);
    *o2 = __floats2bfloat162_rn(acc0, acc1);
}

extern "C" int launch_dflash2_grouped_conv_bf16(
    const void* x, const void* delta, const void* base, void* out,
    int num_rows, int num_channels, int x_stride_row,
    int delta_stride_row, int delta_stride_tap, int base_stride_tap,
    int block_size, int group_size, cudaStream_t stream
) {
    if (num_rows <= 0) return 0;
    int threads = 256;
    dim3 grid(((num_channels / 2) + threads - 1) / threads, num_rows);
    dflash2_grouped_conv_bf16_kernel<<<grid, threads, 0, stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)delta, (const __nv_bfloat16*)base, (__nv_bfloat16*)out,
        num_rows, num_channels, x_stride_row, delta_stride_row, delta_stride_tap, base_stride_tap,
        block_size, group_size
    );
    return (int)cudaGetLastError();
}
