// Fused LayerNorm(4096, no affine) + (1 + scale) + ConvRot-256 + INT8 rowwise producer (Qwen-Image 2.1), pure CUDA C ABI.
// Reproduces adaln_kernel<bf16,true> (stats=0) and adaln_warp_kernel<bf16,true> (stats=1) reduction order bit-for-bit.
// Compiled WITH --use_fast_math to match the upstream quantization and fast reciprocal/rsqrt semantics.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>
#include "diffusion_exato.h"

namespace pq {

constexpr unsigned kFull = 0xffffffffu;
constexpr int KD = 4096;
constexpr int NTHR = 64;
constexpr int NVW = 8;

__device__ __forceinline__ float rbf(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__device__ __forceinline__ void unpack2(uint32_t w, float& lo, float& hi) {
    lo = __uint_as_float(w << 16);
    hi = __uint_as_float(w & 0xffff0000u);
}
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
    __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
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

__device__ __forceinline__ uint32_t quant4(const float (&v)[4], float scale_t) {
    int qi[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float scaled = rbf(v[i] / scale_t);
        float quantized = nearbyintf(scaled);
        quantized = fminf(127.0f, fmaxf(-128.0f, quantized));
        qi[i] = static_cast<int>(static_cast<int8_t>(quantized));
    }
    const uint32_t t = __byte_perm(static_cast<uint32_t>(qi[0]), static_cast<uint32_t>(qi[1]), 0x4040);
    const uint32_t u = __byte_perm(static_cast<uint32_t>(qi[2]), static_cast<uint32_t>(qi[3]), 0x4040);
    return __byte_perm(t, u, 0x5410);
}

__device__ __forceinline__ void acc_vec(const uint4 v, float& s, float& sq) {
    const uint32_t ww[4] = {v.x, v.y, v.z, v.w};
    float f[8];
#pragma unroll
    for (int w = 0; w < 4; ++w) unpack2(ww[w], f[2 * w], f[2 * w + 1]);
#pragma unroll
    for (int e = 0; e < 8; ++e) { s = s + f[e]; sq = fmaf(f[e], f[e], sq); }
}

__device__ __forceinline__ void tree(float& a, float& b) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a += __shfl_down_sync(kFull, a, off);
        b += __shfl_down_sync(kFull, b, off);
    }
}

template<int STATS>
__global__ void __launch_bounds__(NTHR)
pq_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ scale_mod,
          int8_t* __restrict__ q, float* __restrict__ scales, int N, int n0, int cnt, int group, float eps) {
    __shared__ float vws[NVW], vwq[NVW];
    __shared__ float wmax[2];
    __shared__ float bc[2];
    const int rc = blockIdx.x;
    const int b = rc / cnt;
    const int n = n0 + (rc - b * cnt);
    const int64_t row = static_cast<int64_t>(b) * N + n;
    const int mrow = rc / group;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = lane & 3;
    const int gsub = lane >> 2;
    const int g = warp * 8 + gsub;
    const int64_t in_row = row * KD;
    const __nv_bfloat16* __restrict__ s_row = scale_mod + static_cast<int64_t>(mrow) * KD;
    const int64_t col = static_cast<int64_t>(g) * 256 + d * 64;

    uint4 raw[8];
    {
        const uint4* p = reinterpret_cast<const uint4*>(x + in_row + col);
#pragma unroll
        for (int c = 0; c < 8; ++c) raw[c] = ldg16(p + c);
    }

    float tot_s = 0.0f, tot_sq = 0.0f;
    if constexpr (STATS == 0) {
        const uint4* xv = reinterpret_cast<const uint4*>(x + in_row);
        uint4 v[4][2];
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int vw = warp + it * 2;
#pragma unroll
            for (int i = 0; i < 2; ++i) v[it][i] = ldg16(xv + vw * 32 + lane + 256 * i);
        }
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int vw = warp + it * 2;
            float s = 0.0f, sq = 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) acc_vec(v[it][i], s, sq);
            tree(s, sq);
            if (lane == 0) { vws[vw] = s; vwq[vw] = sq; }
        }
        __syncthreads();
#pragma unroll
        for (int w = 0; w < NVW; ++w) { tot_s += vws[w]; tot_sq += vwq[w]; }
    } else {
        if (warp == 0) {
            const unsigned short* xr = reinterpret_cast<const unsigned short*>(x + in_row);
            float s = 0.0f, sq = 0.0f;
#pragma unroll 16
            for (int j = 0; j < KD / 32; ++j) {
                const float f = __uint_as_float(static_cast<uint32_t>(__ldg(xr + lane + 32 * j)) << 16);
                s += f;
                sq = fmaf(f, f, sq);
            }
            tree(s, sq);
            if (lane == 0) { bc[0] = s; bc[1] = sq; }
        }
        __syncthreads();
        tot_s = bc[0];
        tot_sq = bc[1];
    }
    const float inv_d = 1.0f / static_cast<float>(KD);
    const float mean = tot_s * inv_d;
    const float var = fmaxf(0.0f, fmaf(tot_sq, inv_d, -(mean * mean)));
    const float rstd = rsqrtf(var + eps);

    float a[64];
    {
        const uint4* ps = reinterpret_cast<const uint4*>(s_row + col);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint4 sv = ldg16(ps + c);
            const uint32_t xw[4] = {raw[c].x, raw[c].y, raw[c].z, raw[c].w};
            const uint32_t sw[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float x0, x1, s0, s1;
                unpack2(xw[w], x0, x1);
                unpack2(sw[w], s0, s1);
                const float r0 = fmaf(rstd * (x0 - mean), s0 + 1.0f, 0.0f);
                const float r1 = fmaf(rstd * (x1 - mean), s1 + 1.0f, 0.0f);
                unpack2(pack2(r0, r1), a[c * 8 + w * 2], a[c * 8 + w * 2 + 1]);
            }
        }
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
    amax = fmaxf(wmax[0], wmax[1]);
    const float sc = fmaxf(fminf(amax, 3.38953139e38f) * (1.0f / 127.0f), 1.0e-30f);
    if (threadIdx.x == 0) scales[row] = sc;
    const float scale_t = rbf(sc);

    uint32_t w[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) w[i] = pack2(a[2 * i], a[2 * i + 1]);
    uint4* qp = reinterpret_cast<uint4*>(q + in_row + col);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint32_t o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v[4];
            unpack2(w[c * 8 + j * 2], v[0], v[1]);
            unpack2(w[c * 8 + j * 2 + 1], v[2], v[3]);
            o[j] = quant4(v, scale_t);
        }
        uint4 ov; ov.x = o[0]; ov.y = o[1]; ov.z = o[2]; ov.w = o[3];
        qp[c] = ov;
    }
}

}  // namespace pq

extern "C" int de_prod_adaln_quant(
    const void* x, const void* scale, int8_t* q, float* s,
    int64_t B, int64_t N, int64_t R, int64_t n0, int64_t cnt, float eps, int stats, void* stream) {
    if (!x || !scale || !q || !s) return 1;
    if (B < 1 || N < 0 || R < 1 || (stats != 0 && stats != 1)) return 2;
    if ((reinterpret_cast<uintptr_t>(x) & 15) != 0 || (reinterpret_cast<uintptr_t>(scale) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(q) & 15) != 0) return 3;
    if (cnt < 0) cnt = N - n0;
    if (n0 < 0 || n0 + cnt > N) return 4;
    const int64_t rows = B * cnt;
    if (rows == 0) return 0;
    if ((rows % R) != 0) return 5;
    const int group = static_cast<int>(rows / R);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (stats == 0) {
        pq::pq_kernel<0><<<(unsigned)rows, pq::NTHR, 0, st>>>(
            (const __nv_bfloat16*)x, (const __nv_bfloat16*)scale, q, s, (int)N, (int)n0, (int)cnt, group, eps);
    } else {
        pq::pq_kernel<1><<<(unsigned)rows, pq::NTHR, 0, st>>>(
            (const __nv_bfloat16*)x, (const __nv_bfloat16*)scale, q, s, (int)N, (int)n0, (int)cnt, group, eps);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 6;
}
