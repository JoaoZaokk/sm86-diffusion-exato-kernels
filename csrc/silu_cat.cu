// Fused silu(mlp[:m2]) * mlp[m2:] written directly into the concat buffer [attn, mlp_out] (bf16), pure CUDA C ABI.
// Used in FLUX.2 single-stream blocks. Compiled WITHOUT --use_fast_math so expf matches ATen.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "diffusion_exato.h"

__global__ void silu_cat_kernel(const __nv_bfloat16* __restrict__ mlp, long mlp_stride, int m2,
                                const __nv_bfloat16* __restrict__ attn, long attn_stride, int hid,
                                __nv_bfloat16* __restrict__ out, long out_stride, long tokens) {
    const long t = blockIdx.y;
    if (t >= tokens) return;
    const int ncol = hid + m2;
    for (int c = (blockIdx.x * blockDim.x + threadIdx.x) * 8; c < ncol; c += gridDim.x * blockDim.x * 8) {
        __nv_bfloat16 r[8];
        if (c < hid) {
            *reinterpret_cast<uint4*>(r) = *reinterpret_cast<const uint4*>(attn + t * attn_stride + c);
        } else {
            const int j = c - hid;
            __nv_bfloat16 a[8], b[8];
            *reinterpret_cast<uint4*>(a) = *reinterpret_cast<const uint4*>(mlp + t * mlp_stride + j);
            *reinterpret_cast<uint4*>(b) = *reinterpret_cast<const uint4*>(mlp + t * mlp_stride + m2 + j);
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const float x = __bfloat162float(a[i]);
                const float s = __bfloat162float(__float2bfloat16_rn(__fdiv_rn(x, __fadd_rn(1.0f, expf(-x)))));
                r[i] = __float2bfloat16_rn(__fmul_rn(s, __bfloat162float(b[i])));
            }
        }
        *reinterpret_cast<uint4*>(out + t * out_stride + c) = *reinterpret_cast<uint4*>(r);
    }
}

extern "C" int de_silu_cat(
    const void* attn, int64_t attn_stride, const void* mlp, int64_t mlp_stride, void* out,
    int64_t B, int64_t L, int hid, int m2, void* stream) {
    if (!attn || !mlp || !out) return 1;
    if (B < 1 || L < 1 || hid < 0 || m2 < 0) return 2;
    const long tokens = (long)(B * L);
    if (tokens > 65535) return 3;
    if ((hid % 8) != 0 || (m2 % 8) != 0 || (attn_stride % 8) != 0 || (mlp_stride % 8) != 0) return 4;
    if ((reinterpret_cast<uintptr_t>(attn) & 15) != 0 || (reinterpret_cast<uintptr_t>(mlp) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(out) & 15) != 0) return 5;
    const int threads = 256;
    const int bx = (hid + m2 + threads * 8 - 1) / (threads * 8);
    dim3 grid(bx, (unsigned)tokens);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    silu_cat_kernel<<<grid, threads, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(mlp), (long)mlp_stride, m2,
        reinterpret_cast<const __nv_bfloat16*>(attn), (long)attn_stride, hid,
        reinterpret_cast<__nv_bfloat16*>(out), (long)(hid + m2), tokens);
    return cudaGetLastError() == cudaSuccess ? 0 : 6;
}
