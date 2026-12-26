// Pecas comuns dos dois kernels do Z-Image (JointTransformerBlock, dim 3840, bf16).
// Tudo o que importa para os bits usa PTX explicito: independe de --use_fast_math (FTZ, div.full, contracao em FMA).
#pragma once
#include <cuda_bf16.h>
#include <cstdint>

namespace zk {

constexpr unsigned kFull = 0xffffffffu;
constexpr int D = 3840;            // dim do Z-Image
constexpr int NVEC = D / 4;        // 960 vetores de 4 elementos (vec_size do torch)

__device__ __forceinline__ float xadd(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float xmul(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float xfma(float a, float b, float c) { float r; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
__device__ __forceinline__ float xdiv(float a, float b) { float r; asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
// rsqrtf do torch sem fast-math: rsqrt.approx.f32 (sem .ftz). Para argumentos normais (aqui sempre >= eps) igual ao .ftz.
__device__ __forceinline__ float xrsqrt(float a) { float r; asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
// arredondamento bf16 half-even (c10::BFloat16 a partir de float)
__device__ __forceinline__ float bf16r(float v) {
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}
__device__ __forceinline__ uint32_t bf16bits(float v) {
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}
__device__ __forceinline__ void unpack2(uint32_t w, float& lo, float& hi) {
    lo = __uint_as_float(w << 16);
    hi = __uint_as_float(w & 0xffff0000u);
}

// ---- soma dos quadrados na ORDEM do vectorized_layer_norm_kernel<BFloat16,float,rms_norm=true> do torch 2.13 ----
// O torch lanca blocos (32,4) = 128 "threads virtuais"; a thread virtual t = ty*32 + tx acumula os vetores de 4 elementos
// i = t, t+128, t+256, ... em sequencia (ii = 0..3 dentro do vetor), depois reducao shfl_down 16..1 dentro de cada warp virtual,
// depois entre warps: (w0 + w2) + (w1 + w3).
// Aqui uma warp REAL reproduz os 4 warps virtuais: a lane l guarda o acumulador do warp virtual vw para os vetores
// i = vw*32 + l + 128*k (k = 0..7; vw 2 e 3 so tem k <= 6).
// SQ = 1: acc = fma(v, v, acc) (contracao do nvcc do torch); SQ = 0: acc = acc + v*v com dois arredondamentos.
template <int SQ>
__device__ __forceinline__ float acc_sq(float acc, const float (&v)[4]) {
#pragma unroll
    for (int ii = 0; ii < 4; ii++) acc = (SQ == 1) ? xfma(v[ii], v[ii], acc) : xadd(acc, xmul(v[ii], v[ii]));
    return acc;
}

// reducao intra-warp do torch: val += shfl_down(val, off), off = 16..1. Valido na lane 0.
__device__ __forceinline__ float warp_sum_down(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = xadd(v, __shfl_down_sync(kFull, v, off));
    return v;
}

// sigma2 / N (IEEE) e rstd = rsqrt(sigma2/N + eps), a partir da soma dos 4 warps virtuais
__device__ __forceinline__ float rstd_de_soma(float a0, float a1, float a2, float a3, float eps) {
    const float soma = xadd(xadd(a0, a2), xadd(a1, a3));
    return xrsqrt(xadd(xdiv(soma, (float)D), eps));
}

}  // namespace zk
