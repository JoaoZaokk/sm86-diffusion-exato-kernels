// Fused RMSNorm(3840) + (1 + scale) + ConvRot-256 + INT8 rowwise producer (Z-Image), pure CUDA C ABI.
// Bit-exact against PyTorch eager RMSNorm -> (1 + scale) -> mul -> ConvRot-256 INT8 quantization.
// Norm arithmetic uses explicit PTX rounding (comum.cuh); compiled WITH --use_fast_math for the quantizer epilogue.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>
#include "comum.cuh"
#include "diffusion_exato.h"

using namespace zk;

__device__ __forceinline__ void h4(float& x0, float& x1, float& x2, float& x3) {
    const float y0 = 0.5f * (x0 + x1 + x2 - x3);
    const float y1 = 0.5f * (x0 + x1 - x2 + x3);
    const float y2 = 0.5f * (x0 - x1 + x2 + x3);
    const float y3 = 0.5f * (-x0 + x1 + x2 + x3);
    x0 = y0; x1 = y1; x2 = y2; x3 = y3;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(kFull, v, o));
    return v;
}
__device__ __forceinline__ uint32_t pack2_bf16(float lo, float hi) {
    __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&p);
}
__device__ __forceinline__ void rot_estagios(float (&a)[64], uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3) {
#pragma unroll
    for (int j = 0; j < 16; ++j) h4(a[4 * j], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3]);
#pragma unroll
    for (int hi = 0; hi < 4; ++hi) {
#pragma unroll
        for (int lo = 0; lo < 4; ++lo) {
            const int b = 16 * hi + lo;
            h4(a[b], a[b + 4], a[b + 8], a[b + 12]);
        }
    }
#pragma unroll
    for (int lo = 0; lo < 16; ++lo) h4(a[lo], a[lo + 16], a[lo + 32], a[lo + 48]);
    const int b4 = (threadIdx.x & 31) & ~3;
#pragma unroll
    for (int e = 0; e < 64; ++e) {
        const float v = a[e];
        const float x0 = __shfl_sync(kFull, v, b4);
        const float x1 = __shfl_sync(kFull, v, b4 + 1);
        const float x2 = __shfl_sync(kFull, v, b4 + 2);
        const float x3 = __shfl_sync(kFull, v, b4 + 3);
        const float t0 = __uint_as_float(__float_as_uint(x0) ^ m0);
        const float t1 = __uint_as_float(__float_as_uint(x1) ^ m1);
        const float t2 = __uint_as_float(__float_as_uint(x2) ^ m2);
        const float t3 = __uint_as_float(__float_as_uint(x3) ^ m3);
        a[e] = 0.5f * (t0 + t1 + t2 + t3);
    }
}
__device__ __forceinline__ uint32_t quant4(const float (&v)[4], float scale_t) {
    int qi[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float scaled = __bfloat162float(__float2bfloat16_rn(v[i] / scale_t));
        float quantized = nearbyintf(scaled);
        quantized = fminf(127.0f, fmaxf(-128.0f, quantized));
        qi[i] = static_cast<int>(static_cast<int8_t>(quantized));
    }
    const uint32_t t = __byte_perm(static_cast<uint32_t>(qi[0]), static_cast<uint32_t>(qi[1]), 0x4040);
    const uint32_t u = __byte_perm(static_cast<uint32_t>(qi[2]), static_cast<uint32_t>(qi[3]), 0x4040);
    return __byte_perm(t, u, 0x5410);
}

template <int SQ>
__global__ void __launch_bounds__(64) pre_mod_quant_kernel(
        const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ sc,
        int8_t* __restrict__ q, float* __restrict__ scales, long L, int sc_por_lote, float eps) {
    __shared__ float sm[4];
    const long row = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const uint2* xr = reinterpret_cast<const uint2*>(x + row * D);
    float acc[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int vw = warp * 2 + h;
        const int kn = warp ? 7 : 8;
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            if (k < kn) {
                const uint2 raw = __ldg(xr + vw * 32 + lane + 128 * k);
                float v[4];
                unpack2(raw.x, v[0], v[1]);
                unpack2(raw.y, v[2], v[3]);
                a = acc_sq<SQ>(a, v);
            }
        }
        acc[h] = warp_sum_down(a);
    }
    if (warp == 1 && lane == 0) { sm[0] = acc[0]; sm[1] = acc[1]; }
    __syncthreads();
    if (threadIdx.x == 0) {
        sm[2] = rstd_de_soma(acc[0], acc[1], sm[0], sm[1], eps);
    }
    __syncthreads();
    const float rstd = sm[2];

    const int d = lane & 3;
    const int gsub = lane >> 2;
    const int group = warp * 8 + gsub;
    const bool active = group < D / 256;
    const uint32_t kSign = 0x80000000u;
    const uint32_t m0 = (d == 3) ? kSign : 0u;
    const uint32_t m1 = (d == 2) ? kSign : 0u;
    const uint32_t m2 = (d == 1) ? kSign : 0u;
    const uint32_t m3 = (d == 0) ? kSign : 0u;
    const __nv_bfloat16* scr = sc + (sc_por_lote ? (row / L) * D : 0);

    float a[64];
    if (active) {
        const int col = group * 256 + d * 64;
        const uint4* px = reinterpret_cast<const uint4*>(x + row * D + col);
        const uint4* pw = reinterpret_cast<const uint4*>(w + col);
        const uint4* ps = reinterpret_cast<const uint4*>(scr + col);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint4 xv = __ldg(px + c), wv = __ldg(pw + c), sv = __ldg(ps + c);
            const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w}, ww[4] = {wv.x, wv.y, wv.z, wv.w}, sw[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float xe[2], ge[2], se[2];
                unpack2(xw[j], xe[0], xe[1]);
                unpack2(ww[j], ge[0], ge[1]);
                unpack2(sw[j], se[0], se[1]);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float n = bf16r(xmul(ge[h], xmul(rstd, xe[h])));
                    const float u = bf16r(xadd(1.0f, se[h]));
                    a[c * 8 + j * 2 + h] = bf16r(xmul(n, u));
                }
            }
        }
    } else {
#pragma unroll
        for (int e = 0; e < 64; ++e) a[e] = 0.0f;
    }
    rot_estagios(a, m0, m1, m2, m3);

    __shared__ float wmax[2];
    float amax = 0.0f;
#pragma unroll
    for (int e = 0; e < 64; ++e) amax = fmaxf(amax, fabsf(a[e]));
    amax = warp_max(amax);
    if (lane == 0) wmax[warp] = amax;
    __syncthreads();
    amax = fmaxf(wmax[0], wmax[1]);
    const float scale = fmaxf(fminf(amax, 3.38953139e38f) * (1.0f / 127.0f), 1.0e-30f);
    if (threadIdx.x == 0) scales[row] = scale;
    const float scale_t = __bfloat162float(__float2bfloat16_rn(scale));

    if (active) {
        uint32_t wq[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) wq[i] = pack2_bf16(a[2 * i], a[2 * i + 1]);
        const long col = (long)group * 256 + d * 64;
        uint4* qp = reinterpret_cast<uint4*>(q + row * D + col);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t o[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v[4];
                unpack2(wq[c * 8 + j * 2], v[0], v[1]);
                unpack2(wq[c * 8 + j * 2 + 1], v[2], v[3]);
                o[j] = quant4(v, scale_t);
            }
            uint4 ov; ov.x = o[0]; ov.y = o[1]; ov.z = o[2]; ov.w = o[3];
            qp[c] = ov;
        }
    }
}

extern "C" int de_pre_mod_quant(
    const void* x, const void* w, const void* scale, int8_t* q, float* s,
    int64_t B, int64_t L, int sc_per_batch, float eps, int sq, void* stream) {
    if (!x || !w || !scale || !q || !s) return 1;
    if (B < 0 || L < 0 || (sq != 0 && sq != 1)) return 2;
    if ((reinterpret_cast<uintptr_t>(x) & 15) != 0 || (reinterpret_cast<uintptr_t>(w) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(scale) & 15) != 0 || (reinterpret_cast<uintptr_t>(q) & 15) != 0) return 3;
    const long rows = (long)(B * L);
    if (rows == 0) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (sq == 1) {
        pre_mod_quant_kernel<1><<<(unsigned)rows, 64, 0, st>>>(
            (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (const __nv_bfloat16*)scale,
            q, s, (long)L, sc_per_batch ? 1 : 0, eps);
    } else {
        pre_mod_quant_kernel<0><<<(unsigned)rows, 64, 0, st>>>(
            (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (const __nv_bfloat16*)scale,
            q, s, (long)L, sc_per_batch ? 1 : 0, eps);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 4;
}
