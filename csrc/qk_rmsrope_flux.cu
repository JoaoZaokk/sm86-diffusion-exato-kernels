// Strided fused QK-RMSNorm + RoPE (head_dim = 128, bf16, [B, L, C] with arbitrary token stride), pure CUDA C ABI.
// Used for FLUX.2 single-stream blocks where Q and K are slices of a fused projection.
// Compiled WITHOUT --use_fast_math so IEEE rounding and rsqrtf match ATen.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "diffusion_exato.h"

template <int SQ, int ROPE, bool DO_ROPE>
__global__ void __launch_bounds__(256) qk_rmsrope_strided_kernel(
        const __nv_bfloat16* __restrict__ x, const float* __restrict__ freqs, const float* __restrict__ gamma,
        __nv_bfloat16* __restrict__ out, long rows, int heads, int seq, int fbatch, long tok_stride, float eps) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const long tok = row / heads, hh = row % heads;
    const uint2 raw = reinterpret_cast<const uint2*>(x + tok * tok_stride + hh * 128)[lane];
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    float v[4] = {__low2float(a), __high2float(a), __low2float(b), __high2float(b)};
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        if (SQ == 1) s = __fmaf_rn(v[i], v[i], s);
        else s = __fadd_rn(s, __fmul_rn(v[i], v[i]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, off));
    s = __shfl_sync(0xffffffffu, s, 0);
    const float rstd = rsqrtf(__fadd_rn(__fdiv_rn(s, 128.f), eps));
    const float4 g = reinterpret_cast<const float4*>(gamma)[lane];
    const float gv[4] = {g.x, g.y, g.z, g.w};
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; i++) y[i] = __bfloat162float(__float2bfloat16_rn(__fmul_rn(gv[i], __fmul_rn(rstd, v[i]))));
    float o[4];
    if (DO_ROPE) {
        const long l = (row / heads) % seq;
        const long fl = fbatch ? (row / heads) : l;
        const float4* f = reinterpret_cast<const float4*>(freqs + (fl * 64 + lane * 2) * 4);
#pragma unroll
        for (int p = 0; p < 2; p++) {
            const float4 F = f[p];
            const float y0 = y[2 * p], y1 = y[2 * p + 1];
            if (ROPE == 0) {
                o[2 * p] = __fadd_rn(__fmul_rn(F.x, y0), __fmul_rn(F.y, y1));
                o[2 * p + 1] = __fadd_rn(__fmul_rn(F.z, y0), __fmul_rn(F.w, y1));
            } else if (ROPE == 1) {
                o[2 * p] = __fmaf_rn(F.x, y0, __fmul_rn(F.y, y1));
                o[2 * p + 1] = __fmaf_rn(F.z, y0, __fmul_rn(F.w, y1));
            } else {
                o[2 * p] = __fmaf_rn(F.y, y1, __fmul_rn(F.x, y0));
                o[2 * p + 1] = __fmaf_rn(F.w, y1, __fmul_rn(F.z, y0));
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; i++) o[i] = y[i];
    }
    __nv_bfloat162 oa = __floats2bfloat162_rn(o[0], o[1]);
    __nv_bfloat162 ob = __floats2bfloat162_rn(o[2], o[3]);
    uint2 w;
    w.x = *reinterpret_cast<unsigned*>(&oa);
    w.y = *reinterpret_cast<unsigned*>(&ob);
    reinterpret_cast<uint2*>(out + row * 128)[lane] = w;
}

template <int SQ, int ROPE, bool DO_ROPE>
static void lanca(const void* x, const float* freqs, const float* gamma, void* out,
                  long rows, int heads, int seq, int fbatch, long tok_stride, float eps, cudaStream_t st) {
    const int warps = 8;
    const unsigned grid = (unsigned)((rows + warps - 1) / warps);
    qk_rmsrope_strided_kernel<SQ, ROPE, DO_ROPE><<<grid, warps * 32, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), freqs, gamma,
        reinterpret_cast<__nv_bfloat16*>(out), rows, heads, seq, fbatch, tok_stride, eps);
}

extern "C" int de_qk_rmsrope_strided(
    const void* x, const float* freqs, const float* gamma, void* out,
    int64_t B, int64_t L, int64_t heads, int64_t tok_stride, int64_t fbatch, float eps, int modo, void* stream) {
    if (!x || !freqs || !gamma || !out) return 1;
    if (B < 1 || L < 1 || heads < 1 || tok_stride < heads * 128 || (tok_stride % 4) != 0) return 2;
    if ((reinterpret_cast<uintptr_t>(x) & 7) != 0 || (reinterpret_cast<uintptr_t>(out) & 7) != 0) return 3;
    const int sq = modo / 10, rope = modo % 10;
    if ((sq != 0 && sq != 1) || (rope != 0 && rope != 1 && rope != 2 && rope != 9)) return 4;
    const long rows = (long)(B * L * heads);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
#define L_(S, R, D) lanca<S, R, D>(x, freqs, gamma, out, rows, (int)heads, (int)L, (int)(fbatch != 0), (long)tok_stride, eps, st)
    if (sq == 1) {
        if (rope == 0) L_(1, 0, true); else if (rope == 1) L_(1, 1, true); else if (rope == 2) L_(1, 2, true);
        else L_(1, 0, false);
    } else {
        if (rope == 0) L_(0, 0, true); else if (rope == 1) L_(0, 1, true); else if (rope == 2) L_(0, 2, true);
        else L_(0, 0, false);
    }
#undef L_
    return cudaGetLastError() == cudaSuccess ? 0 : 5;
}
