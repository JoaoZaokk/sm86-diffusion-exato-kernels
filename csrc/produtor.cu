// Fused RMSNorm + adaLN + ConvRot-256 FWHT + INT8 rowwise quantizer producer (pure CUDA C ABI).
// Reads x once from DRAM and writes only INT8 activations and fp32 row scales.
// Reproduces the reduction tree of adaln_kernel (256 virtual threads, warp shfl_down 16..1, sequential warp sum).
// Must be compiled with --use_fast_math and -DPR_WT=1 for exact bit parity and unrolled loads.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>
#include "diffusion_exato.h"

namespace pr {

constexpr unsigned kFull = 0xffffffffu;

template<typename T> __device__ __forceinline__ float to_float(T v);
template<> __device__ __forceinline__ float to_float<__half>(__half v) { return __half2float(v); }
template<> __device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template<typename T> __device__ __forceinline__ T from_float(float v);
template<> __device__ __forceinline__ __half from_float<__half>(float v) { return __float2half_rn(v); }
template<> __device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

template<typename T> __device__ __forceinline__ float finite_max_for_dtype();
template<> __device__ __forceinline__ float finite_max_for_dtype<__half>() { return 65504.0f; }
template<> __device__ __forceinline__ float finite_max_for_dtype<__nv_bfloat16>() { return 3.38953139e38f; }

template<typename T> __device__ __forceinline__ void unpack2(uint32_t w, float& lo, float& hi);
template<> __device__ __forceinline__ void unpack2<__nv_bfloat16>(uint32_t w, float& lo, float& hi) {
    lo = __uint_as_float(w << 16);
    hi = __uint_as_float(w & 0xffff0000u);
}
template<> __device__ __forceinline__ void unpack2<__half>(uint32_t w, float& lo, float& hi) {
    float2 f = __half22float2(*reinterpret_cast<__half2*>(&w));
    lo = f.x; hi = f.y;
}
template<typename T> __device__ __forceinline__ uint32_t pack2(float lo, float hi);
template<> __device__ __forceinline__ uint32_t pack2<__nv_bfloat16>(float lo, float hi) {
    __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&p);
}
template<> __device__ __forceinline__ uint32_t pack2<__half>(float lo, float hi) {
    __half2 p = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&p);
}

__device__ __forceinline__ void h4(float& x0, float& x1, float& x2, float& x3) {
    const float y0 = 0.5f * (x0 + x1 + x2 - x3);
    const float y1 = 0.5f * (x0 + x1 - x2 + x3);
    const float y2 = 0.5f * (x0 - x1 + x2 + x3);
    const float y3 = 0.5f * (-x0 + x1 + x2 + x3);
    x0 = y0; x1 = y1; x2 = y2; x3 = y3;
}

__device__ __forceinline__ uint4 ldg16(const uint4* p) { return __ldg(p); }

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(kFull, v, o));
    return v;
}

__device__ __forceinline__ void fwht256(float (&a)[64], uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3) {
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

template<typename T>
__device__ __forceinline__ uint32_t quant4(const float (&v)[4], float scale_t) {
    int qi[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float scaled = to_float(from_float<T>(v[i] / scale_t));
        float quantized = nearbyintf(scaled);
        quantized = fminf(127.0f, fmaxf(-128.0f, quantized));
        qi[i] = static_cast<int>(static_cast<int8_t>(quantized));
    }
    const uint32_t t = __byte_perm(static_cast<uint32_t>(qi[0]), static_cast<uint32_t>(qi[1]), 0x4040);
    const uint32_t u = __byte_perm(static_cast<uint32_t>(qi[2]), static_cast<uint32_t>(qi[3]), 0x4040);
    return __byte_perm(t, u, 0x5410);
}

#ifndef PR_WT
#define PR_WT 1
#endif

template<typename T, int WT>
__global__ void __launch_bounds__(256)
produtor_kernel(const T* __restrict__ x, const T* __restrict__ scale_mod, const T* __restrict__ shift_mod,
                int8_t* __restrict__ q, float* __restrict__ scales, int K, int group, float eps) {
    __shared__ float vwsum[8];
    __shared__ float wmax[8];
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = (WT > 0) ? WT : (blockDim.x >> 5);
    const int d = lane & 3;
    const int gsub = lane >> 2;
    const int n_groups = K >> 8;
    const int n_vec = K >> 3;
    const int g = warp * 8 + gsub;
    const bool active = g < n_groups;
    const int64_t in_row = static_cast<int64_t>(row) * K;
    const int mrow = (group == 1) ? row : row / group;
    const T* __restrict__ s_row = scale_mod + static_cast<int64_t>(mrow) * K;
    const T* __restrict__ sh_row = shift_mod + static_cast<int64_t>(mrow) * K;
    const int64_t col = static_cast<int64_t>(g) * 256 + d * 64;

    uint4 raw[8];
    if (active) {
        const uint4* p = reinterpret_cast<const uint4*>(x + in_row + col);
        #pragma unroll
        for (int c = 0; c < 8; ++c) raw[c] = ldg16(p + c);
    }

    const int nvw = min(8, (n_vec + 31) >> 5);
    {
        const uint4* xv = reinterpret_cast<const uint4*>(x + in_row);
        if constexpr (WT > 0) {
            constexpr int ITERS = (8 + WT - 1) / WT;
            uint4 v[ITERS][WT];
            #pragma unroll
            for (int it = 0; it < ITERS; ++it) {
                const int vw = warp + it * WT;
                #pragma unroll
                for (int i = 0; i < WT; ++i) {
                    const int vi = vw * 32 + lane + 256 * i;
                    if (vw < nvw && vi < n_vec) v[it][i] = ldg16(xv + vi); else v[it][i] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            #pragma unroll
            for (int it = 0; it < ITERS; ++it) {
                const int vw = warp + it * WT;
                if (vw < nvw) {
                    float acc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < WT; ++i) {
                        if (vw * 32 + lane + 256 * i < n_vec) {
                            const uint32_t ww[4] = {v[it][i].x, v[it][i].y, v[it][i].z, v[it][i].w};
                            #pragma unroll
                            for (int w = 0; w < 4; ++w) {
                                float f0, f1;
                                unpack2<T>(ww[w], f0, f1);
                                acc += f0 * f0;
                                acc += f1 * f1;
                            }
                        }
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(kFull, acc, off);
                    if (lane == 0) vwsum[vw] = acc;
                }
            }
        } else {
            for (int vw = warp; vw < nvw; vw += nwarps) {
                const int t = vw * 32 + lane;
                uint4 v[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int vi = t + 256 * i;
                    if (vi < n_vec) v[i] = ldg16(xv + vi); else v[i] = make_uint4(0u, 0u, 0u, 0u);
                }
                float acc = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (t + 256 * i < n_vec) {
                        const uint32_t ww[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            float f0, f1;
                            unpack2<T>(ww[w], f0, f1);
                            acc += f0 * f0;
                            acc += f1 * f1;
                        }
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(kFull, acc, off);
                if (lane == 0) vwsum[vw] = acc;
            }
        }
        __syncthreads();
    }
    float tot = 0.0f;
    for (int w = 0; w < nvw; ++w) tot += vwsum[w];
    const float inv_d = 1.0f / static_cast<float>(K);
    const float rstd = rsqrtf(tot * inv_d + eps);

    float a[64];
    if (active) {
        const uint4* ps = reinterpret_cast<const uint4*>(s_row + col);
        const uint4* psh = reinterpret_cast<const uint4*>(sh_row + col);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint4 sv = ldg16(ps + c);
            const uint4 shv = ldg16(psh + c);
            const uint32_t xw[4] = {raw[c].x, raw[c].y, raw[c].z, raw[c].w};
            const uint32_t sw[4] = {sv.x, sv.y, sv.z, sv.w};
            const uint32_t hw[4] = {shv.x, shv.y, shv.z, shv.w};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float x0, x1, s0, s1, h0, h1;
                unpack2<T>(xw[w], x0, x1);
                unpack2<T>(sw[w], s0, s1);
                unpack2<T>(hw[w], h0, h1);
                const float r0 = x0 * rstd * (1.0f + s0) + h0;
                const float r1 = x1 * rstd * (1.0f + s1) + h1;
                unpack2<T>(pack2<T>(r0, r1), a[c * 8 + w * 2], a[c * 8 + w * 2 + 1]);
            }
        }
    } else {
        #pragma unroll
        for (int e = 0; e < 64; ++e) a[e] = 0.0f;
    }
    const uint32_t kSign = 0x80000000u;
    const uint32_t m0 = (d == 3) ? kSign : 0u;
    const uint32_t m1 = (d == 2) ? kSign : 0u;
    const uint32_t m2 = (d == 1) ? kSign : 0u;
    const uint32_t m3 = (d == 0) ? kSign : 0u;
    fwht256(a, m0, m1, m2, m3);

    float amax = 0.0f;
    #pragma unroll
    for (int e = 0; e < 64; ++e) amax = fmaxf(amax, fabsf(a[e]));
    amax = warp_max(amax);
    if (lane == 0) wmax[warp] = amax;
    __syncthreads();
    amax = wmax[0];
    for (int w = 1; w < nwarps; ++w) amax = fmaxf(amax, wmax[w]);
    const float sc = fmaxf(fminf(amax, finite_max_for_dtype<T>()) * (1.0f / 127.0f), 1.0e-30f);
    if (threadIdx.x == 0) scales[row] = sc;
    const float scale_t = to_float(from_float<T>(sc));

    if (active) {
        uint32_t w[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) w[i] = pack2<T>(a[2 * i], a[2 * i + 1]);
        uint4* qp = reinterpret_cast<uint4*>(q + in_row + col);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t o[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v[4];
                unpack2<T>(w[c * 8 + j * 2], v[0], v[1]);
                unpack2<T>(w[c * 8 + j * 2 + 1], v[2], v[3]);
                o[j] = quant4<T>(v, scale_t);
            }
            uint4 ov; ov.x = o[0]; ov.y = o[1]; ov.z = o[2]; ov.w = o[3];
            qp[c] = ov;
        }
    }
}

template<typename T>
void launch(const T* x, const T* s, const T* sh, int8_t* q, float* sc, int64_t M, int K, int group, float eps, cudaStream_t stream) {
    const int warps = ((K >> 8) + 7) >> 3;
#if PR_WT
    switch (warps) {
        case 1: produtor_kernel<T, 1><<<static_cast<unsigned>(M), 32, 0, stream>>>(x, s, sh, q, sc, K, group, eps); break;
        case 2: produtor_kernel<T, 2><<<static_cast<unsigned>(M), 64, 0, stream>>>(x, s, sh, q, sc, K, group, eps); break;
        case 3: produtor_kernel<T, 3><<<static_cast<unsigned>(M), 96, 0, stream>>>(x, s, sh, q, sc, K, group, eps); break;
        case 4: produtor_kernel<T, 4><<<static_cast<unsigned>(M), 128, 0, stream>>>(x, s, sh, q, sc, K, group, eps); break;
        case 5: produtor_kernel<T, 5><<<static_cast<unsigned>(M), 160, 0, stream>>>(x, s, sh, q, sc, K, group, eps); break;
        case 6: produtor_kernel<T, 6><<<static_cast<unsigned>(M), 192, 0, stream>>>(x, s, sh, q, sc, K, group, eps); break;
        case 7: produtor_kernel<T, 7><<<static_cast<unsigned>(M), 224, 0, stream>>>(x, s, sh, q, sc, K, group, eps); break;
        default: produtor_kernel<T, 8><<<static_cast<unsigned>(M), 256, 0, stream>>>(x, s, sh, q, sc, K, group, eps); break;
    }
#else
    produtor_kernel<T, 0><<<static_cast<unsigned>(M), warps * 32, 0, stream>>>(x, s, sh, q, sc, K, group, eps);
#endif
}

}  // namespace pr

extern "C" int de_rmsnorm_adaln_quant256(
    const void* x, const void* scale, const void* shift, int8_t* q, float* scales,
    int64_t M, int64_t K, int64_t R, float eps, int dtype, void* stream) {
    if (!x || !scale || !shift || !q || !scales) return 1;
    if (M < 0 || K < 256 || K > 16384 || (K % 256) != 0) return 2;
    if (R < 1 || (M > 0 && (M % R) != 0)) return 3;
    if ((reinterpret_cast<uintptr_t>(x) & 15) != 0 || (reinterpret_cast<uintptr_t>(scale) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(shift) & 15) != 0 || (reinterpret_cast<uintptr_t>(q) & 15) != 0) return 4;
    if (M == 0) return 0;
    const int group = static_cast<int>(M / R);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (dtype == 1) {
        pr::launch<__nv_bfloat16>(reinterpret_cast<const __nv_bfloat16*>(x),
                                  reinterpret_cast<const __nv_bfloat16*>(scale),
                                  reinterpret_cast<const __nv_bfloat16*>(shift),
                                  q, scales, M, static_cast<int>(K), group, eps, st);
    } else if (dtype == 0) {
        pr::launch<__half>(reinterpret_cast<const __half*>(x),
                           reinterpret_cast<const __half*>(scale),
                           reinterpret_cast<const __half*>(shift),
                           q, scales, M, static_cast<int>(K), group, eps, st);
    } else {
        return 5;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 6;
}
