// Vectorized ConvRot-256 INT8 rowwise activation quantizer with fused activations (pure CUDA C ABI).
// Bit-exact against the ConvRot-256 FWHT-256 radix-4 rowwise quantizer specification:
//   - Row width K (multiple of 256, 256 <= K <= 16384), groups of 256 columns.
//   - Per group: 4 radix-4 Hadamard stages (S=1,4,16 in-thread, S=64 via __shfl_sync across 4 lanes).
//   - Row absmax across all groups in fp32; scale = max(min(absmax, FLTMAX_T) * (1/127), 1e-30).
//   - Quantization: v = T(y); s_t = T(scale); q = clamp(nearbyintf(T(v / s_t)), -128, 127).
//   - Optional stochastic rounding (PCG hash) for act 0 / 2.
//   - Fused activations:
//       act 0: identity
//       act 2: SwiGLU single-pointer [gate | up] (fast-math expf)
//       act 3: swiglu2 two-pointer a=gate, b=up (exact libdevice expf + PTX rounding)
//       act 4: sigmoid_gate two-pointer a=out, b=gate (exact libdevice expf + PTX rounding)
//       act 5: situ single-pointer [hidden | gate] (exact libdevice tanhf/expf + PTX rounding)
// Must be compiled with --use_fast_math so division/expf/FTZ match the reference quantization kernel.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>
#include "diffusion_exato.h"

namespace qv {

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

template<typename T>
__device__ __forceinline__ float stochastic_sum_to_float(float scaled, T rng);
template<>
__device__ __forceinline__ float stochastic_sum_to_float<__half>(float scaled, __half rng) {
    return __half2float(__hadd(__float2half_rn(scaled), rng));
}
template<>
__device__ __forceinline__ float stochastic_sum_to_float<__nv_bfloat16>(float scaled, __nv_bfloat16 rng) {
    return __bfloat162float(__hadd(__float2bfloat16_rn(scaled), rng));
}
__device__ __forceinline__ uint32_t pcg_hash(uint32_t x) {
    const uint32_t state = x * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
template<typename T>
__device__ __forceinline__ T stochastic_rng_value(int64_t idx, uint64_t seed) {
    const uint64_t key = static_cast<uint64_t>(idx) + seed;
    const uint32_t folded = static_cast<uint32_t>(key) ^ static_cast<uint32_t>(key >> 32);
    const float value = static_cast<float>(pcg_hash(folded) >> 8) * 0x1.0p-24f;
    return from_float<T>(value);
}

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

// Explicit PTX arithmetic so fused elementwise activations match PyTorch eager even under --use_fast_math.
extern "C" __device__ float __nv_expf(float);
extern "C" __device__ float __nv_tanhf(float);
__device__ __forceinline__ float xadd(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float xmul(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float xdiv(float a, float b) { float r; asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float bf16r(float v) {
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}
__device__ __forceinline__ float neg_exact(float v) { return __uint_as_float(__float_as_uint(v) ^ 0x80000000u); }
__device__ __forceinline__ float silu_torch(float x) { return xdiv(x, xadd(1.0f, __nv_expf(neg_exact(x)))); }
__device__ __forceinline__ float sigmoid_torch(float x) { return xdiv(1.0f, xadd(1.0f, __nv_expf(neg_exact(x)))); }
__device__ __forceinline__ float tanh_torch(float x) {
    return ((__float_as_uint(x) & 0x7fffffffu) < 0x00800000u) ? x : __nv_tanhf(x);
}

constexpr float kInv4 = static_cast<float>(1.0 / 4.0);
constexpr float kInv25 = static_cast<float>(1.0 / 25.0);

__device__ __forceinline__ float situ_value(float hidden, float gate) {
    const float g4 = bf16r(xmul(gate, kInv4));
    const float tg = bf16r(tanh_torch(g4));
    const float t4 = bf16r(xmul(4.0f, tg));
    const float sg = bf16r(sigmoid_torch(gate));
    const float a = bf16r(xmul(t4, sg));
    const float h25 = bf16r(xmul(hidden, kInv25));
    const float th = bf16r(tanh_torch(h25));
    const float b = bf16r(xmul(25.0f, th));
    return bf16r(xmul(a, b));
}

template<int ACT>
__device__ __forceinline__ float act_value(float g, float u) {
    if constexpr (ACT == 2) {
        return (g / (1.0f + expf(-g))) * u;
    } else if constexpr (ACT == 3) {
        return bf16r(xmul(bf16r(silu_torch(g)), u));
    } else if constexpr (ACT == 4) {
        return bf16r(xmul(g, bf16r(sigmoid_torch(u))));
    } else if constexpr (ACT == 5) {
        return situ_value(g, u);
    } else {
        return g;
    }
}

__device__ __forceinline__ uint4 ldg16(const uint4* p) { return __ldg(p); }
__device__ __forceinline__ void stg16(uint4* p, uint4 v) { *p = v; }

template<typename T, int ACT>
__device__ __forceinline__ void transform_group(const T* __restrict__ x, const T* __restrict__ x2, int64_t in_row, int K, int group,
                                                bool active, int d, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3,
                                                float (&a)[64]) {
    if (active) {
        const int64_t col = static_cast<int64_t>(group) * 256 + d * 64;
        const uint4* p = reinterpret_cast<const uint4*>(x + in_row + col);
        uint4 raw[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) raw[c] = ldg16(p + c);
        if constexpr (ACT >= 2) {
            const uint4* pu = (ACT == 2 || ACT == 5) ? reinterpret_cast<const uint4*>(x + in_row + K + col)
                                                     : reinterpret_cast<const uint4*>(x2 + in_row + col);
            uint4 up[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) up[c] = ldg16(pu + c);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint32_t gw[4] = {raw[c].x, raw[c].y, raw[c].z, raw[c].w};
                const uint32_t uw[4] = {up[c].x, up[c].y, up[c].z, up[c].w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    float g0, g1, u0, u1;
                    unpack2<T>(gw[w], g0, g1);
                    unpack2<T>(uw[w], u0, u1);
                    a[c * 8 + w * 2] = act_value<ACT>(g0, u0);
                    a[c * 8 + w * 2 + 1] = act_value<ACT>(g1, u1);
                }
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint32_t gw[4] = {raw[c].x, raw[c].y, raw[c].z, raw[c].w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    float g0, g1;
                    unpack2<T>(gw[w], g0, g1);
                    a[c * 8 + w * 2] = act_value<ACT>(g0, 0.0f);
                    a[c * 8 + w * 2 + 1] = act_value<ACT>(g1, 0.0f);
                }
            }
        }
    } else {
        #pragma unroll
        for (int e = 0; e < 64; ++e) a[e] = 0.0f;
    }
    // S=1
    #pragma unroll
    for (int j = 0; j < 16; ++j) h4(a[4 * j], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3]);
    // S=4
    #pragma unroll
    for (int hi = 0; hi < 4; ++hi) {
        #pragma unroll
        for (int lo = 0; lo < 4; ++lo) {
            const int b = 16 * hi + lo;
            h4(a[b], a[b + 4], a[b + 8], a[b + 12]);
        }
    }
    // S=16
    #pragma unroll
    for (int lo = 0; lo < 16; ++lo) h4(a[lo], a[lo + 16], a[lo + 32], a[lo + 48]);
    // S=64 via __shfl_sync across the 4 lanes of each group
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

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(kFull, v, o));
    return v;
}

template<typename T, bool STOCH>
__device__ __forceinline__ uint32_t quant4(const float (&v)[4], float scale_t, int64_t idx0, uint64_t seed) {
    int qi[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float scaled = to_float(from_float<T>(v[i] / scale_t));
        float quantized;
        if constexpr (STOCH) {
            const T noise = stochastic_rng_value<T>(idx0 + i, seed);
            quantized = floorf(stochastic_sum_to_float<T>(scaled, noise));
        } else {
            quantized = nearbyintf(scaled);
        }
        quantized = fminf(127.0f, fmaxf(-128.0f, quantized));
        qi[i] = static_cast<int>(static_cast<int8_t>(quantized));
    }
    const uint32_t t = __byte_perm(static_cast<uint32_t>(qi[0]), static_cast<uint32_t>(qi[1]), 0x4040);
    const uint32_t u = __byte_perm(static_cast<uint32_t>(qi[2]), static_cast<uint32_t>(qi[3]), 0x4040);
    return __byte_perm(t, u, 0x5410);
}

template<typename T, int ACT, bool STOCH>
__global__ void __launch_bounds__(256)
quant_kernel(const T* __restrict__ x, const T* __restrict__ x2, int8_t* __restrict__ q, float* __restrict__ scales, int K, uint64_t seed) {
    __shared__ float wmax[8];
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = lane & 3;
    const int gsub = lane >> 2;
    const int n_groups = K >> 8;
    const int group = warp * 8 + gsub;
    const bool active = group < n_groups;
    const int64_t in_row = static_cast<int64_t>(row) * K * ((ACT == 2 || ACT == 5) ? 2 : 1);
    const int64_t out_row = static_cast<int64_t>(row) * K;
    const uint32_t kSign = 0x80000000u;
    const uint32_t m0 = (d == 3) ? kSign : 0u;
    const uint32_t m1 = (d == 2) ? kSign : 0u;
    const uint32_t m2 = (d == 1) ? kSign : 0u;
    const uint32_t m3 = (d == 0) ? kSign : 0u;

    float a[64];
    transform_group<T, ACT>(x, x2, in_row, K, group, active, d, m0, m1, m2, m3, a);
    float amax = 0.0f;
    #pragma unroll
    for (int e = 0; e < 64; ++e) amax = fmaxf(amax, fabsf(a[e]));
    amax = warp_max(amax);
    if (lane == 0) wmax[warp] = amax;
    __syncthreads();
    const int nwarps = blockDim.x >> 5;
    amax = wmax[0];
    for (int w = 1; w < nwarps; ++w) amax = fmaxf(amax, wmax[w]);
    const float scale = fmaxf(fminf(amax, finite_max_for_dtype<T>()) * (1.0f / 127.0f), 1.0e-30f);
    if (threadIdx.x == 0) scales[row] = scale;
    const float scale_t = to_float(from_float<T>(scale));

    if (active) {
        uint32_t w[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) w[i] = pack2<T>(a[2 * i], a[2 * i + 1]);
        const int64_t col = static_cast<int64_t>(group) * 256 + d * 64;
        uint4* qp = reinterpret_cast<uint4*>(q + out_row + col);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t o[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v[4];
                unpack2<T>(w[c * 8 + j * 2], v[0], v[1]);
                unpack2<T>(w[c * 8 + j * 2 + 1], v[2], v[3]);
                o[j] = quant4<T, STOCH>(v, scale_t, out_row + col + c * 16 + j * 4, seed);
            }
            uint4 ov; ov.x = o[0]; ov.y = o[1]; ov.z = o[2]; ov.w = o[3];
            stg16(qp + c, ov);
        }
    }
}

template<typename T, int ACT, bool STOCH>
void launch(const T* x, const T* x2, int8_t* q, float* s, int64_t M, int K, uint64_t seed, cudaStream_t stream) {
    const int n_groups = K >> 8;
    const int warps = (n_groups + 7) >> 3;
    quant_kernel<T, ACT, STOCH><<<static_cast<unsigned>(M), warps * 32, 0, stream>>>(x, x2, q, s, K, seed);
}

template<typename T>
void dispatch(const T* x, const T* x2, int8_t* q, float* s, int64_t M, int K, uint64_t seed, int act, bool stoch, cudaStream_t stream) {
    if (stoch) {
        if (act == 2) launch<T, 2, true>(x, x2, q, s, M, K, seed, stream);
        else launch<T, 0, true>(x, x2, q, s, M, K, seed, stream);
    } else {
        if (act == 2) launch<T, 2, false>(x, x2, q, s, M, K, seed, stream);
        else if (act == 3) launch<T, 3, false>(x, x2, q, s, M, K, seed, stream);
        else if (act == 4) launch<T, 4, false>(x, x2, q, s, M, K, seed, stream);
        else if (act == 5) launch<T, 5, false>(x, x2, q, s, M, K, seed, stream);
        else launch<T, 0, false>(x, x2, q, s, M, K, seed, stream);
    }
}

}  // namespace qv

extern "C" uint32_t de_api_version(void) { return (1u << 16) | 0u; }

extern "C" int de_quant_convrot256(
    const void* x, int8_t* q, float* scales,
    int64_t M, int64_t K, int dtype, int act, int stoch, uint64_t seed, void* stream) {
    if (!x || !q || !scales) return 1;
    if (M < 0 || K < 256 || K > 16384 || (K % 256) != 0) return 2;
    if (act != 0 && act != 2 && act != 5) return 3;
    if (act == 5 && (stoch != 0 || dtype != 1)) return 4;
    if ((reinterpret_cast<uintptr_t>(x) & 15) != 0 || (reinterpret_cast<uintptr_t>(q) & 15) != 0) return 5;
    if (M == 0) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (dtype == 1) {
        qv::dispatch<__nv_bfloat16>(reinterpret_cast<const __nv_bfloat16*>(x), nullptr, q, scales,
                                    M, static_cast<int>(K), seed, act, stoch != 0, st);
    } else if (dtype == 0) {
        qv::dispatch<__half>(reinterpret_cast<const __half*>(x), nullptr, q, scales,
                             M, static_cast<int>(K), seed, act, stoch != 0, st);
    } else {
        return 6;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 7;
}

extern "C" int de_quant_convrot256_pair(
    const void* a, const void* b, int8_t* q, float* scales,
    int64_t M, int64_t K, int act, void* stream) {
    if (!a || !b || !q || !scales) return 1;
    if (M < 0 || K < 256 || K > 16384 || (K % 256) != 0) return 2;
    if (act != 3 && act != 4) return 3;
    if ((reinterpret_cast<uintptr_t>(a) & 15) != 0 || (reinterpret_cast<uintptr_t>(b) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(q) & 15) != 0) return 4;
    if (M == 0) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    qv::dispatch<__nv_bfloat16>(reinterpret_cast<const __nv_bfloat16*>(a),
                                reinterpret_cast<const __nv_bfloat16*>(b),
                                q, scales, M, static_cast<int>(K), 0, act, false, st);
    return cudaGetLastError() == cudaSuccess ? 0 : 5;
}
