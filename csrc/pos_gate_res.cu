// Fused RMSNorm(3840) + tanh_gate * norm(y) + x residual (Z-Image JointTransformerBlock), pure CUDA C ABI.
// Bit-exact against PyTorch eager bf16 sequence:
//   n = F.rms_norm(y, (3840,), w, eps)
//   p = tg * n
//   out = x + p
// Uses explicit PTX rounding from comum.cuh; compiled WITHOUT --use_fast_math.
#include <cuda_runtime.h>
#include <cstdint>
#include "comum.cuh"
#include "diffusion_exato.h"

using namespace zk;

template <int SQ>
__global__ void __launch_bounds__(256) pos_gate_res_kernel(
        const uint2* __restrict__ x, const uint2* __restrict__ y, const uint2* __restrict__ w, const uint2* __restrict__ tg,
        uint2* __restrict__ out, long rows, long L, int tg_por_lote, float eps) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const uint2* yr = y + row * NVEC;
    const uint2* xr = x + row * NVEC;
    uint2* orow = out + row * NVEC;
    const uint2* tr = tg + (tg_por_lote ? (row / L) * NVEC : 0);

    uint2 yv[30];
    float acc[4];
#pragma unroll
    for (int vw = 0; vw < 4; vw++) {
        const int kn = (vw < 2) ? 8 : 7;
        const int j0 = (vw < 2) ? vw * 8 : 16 + (vw - 2) * 7;
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < kn; k++) {
            yv[j0 + k] = __ldg(yr + vw * 32 + lane + 128 * k);
            float v[4];
            unpack2(yv[j0 + k].x, v[0], v[1]);
            unpack2(yv[j0 + k].y, v[2], v[3]);
            a = acc_sq<SQ>(a, v);
        }
        acc[vw] = warp_sum_down(a);
    }
    float rstd = rstd_de_soma(acc[0], acc[1], acc[2], acc[3], eps);
    rstd = __shfl_sync(kFull, rstd, 0);

#pragma unroll
    for (int vw = 0; vw < 4; vw++) {
        const int kn = (vw < 2) ? 8 : 7;
        const int j0 = (vw < 2) ? vw * 8 : 16 + (vw - 2) * 7;
#pragma unroll
        for (int k = 0; k < kn; k++) {
            const int i = vw * 32 + lane + 128 * k;
            const uint2 wr = __ldg(w + i), xx = __ldg(xr + i), tt = __ldg(tr + i);
            float v[4], g[4], xf[4], t[4];
            unpack2(yv[j0 + k].x, v[0], v[1]);
            unpack2(yv[j0 + k].y, v[2], v[3]);
            unpack2(wr.x, g[0], g[1]);
            unpack2(wr.y, g[2], g[3]);
            unpack2(xx.x, xf[0], xf[1]);
            unpack2(xx.y, xf[2], xf[3]);
            unpack2(tt.x, t[0], t[1]);
            unpack2(tt.y, t[2], t[3]);
            uint32_t ob[4];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const float n = bf16r(xmul(g[e], xmul(rstd, v[e])));
                const float p = bf16r(xmul(t[e], n));
                ob[e] = bf16bits(xadd(xf[e], p));
            }
            uint2 o;
            o.x = ob[0] | (ob[1] << 16);
            o.y = ob[2] | (ob[3] << 16);
            orow[i] = o;
        }
    }
}

extern "C" int de_pos_gate_res(
    const void* x, const void* y, const void* w, const void* tg, void* out,
    int64_t B, int64_t L, int tg_per_batch, float eps, int sq, void* stream) {
    if (!x || !y || !w || !tg || !out) return 1;
    if (B < 0 || L < 0 || (sq != 0 && sq != 1)) return 2;
    if ((reinterpret_cast<uintptr_t>(x) & 7) != 0 || (reinterpret_cast<uintptr_t>(y) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(w) & 7) != 0 || (reinterpret_cast<uintptr_t>(tg) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(out) & 7) != 0) return 3;
    const long rows = (long)(B * L);
    if (rows == 0) return 0;
    const int warps = 8;
    const unsigned grid = (unsigned)((rows + warps - 1) / warps);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (sq == 1) {
        pos_gate_res_kernel<1><<<grid, warps * 32, 0, st>>>(
            (const uint2*)x, (const uint2*)y, (const uint2*)w, (const uint2*)tg, (uint2*)out, rows, (long)L, tg_per_batch ? 1 : 0, eps);
    } else {
        pos_gate_res_kernel<0><<<grid, warps * 32, 0, st>>>(
            (const uint2*)x, (const uint2*)y, (const uint2*)w, (const uint2*)tg, (uint2*)out, rows, (long)L, tg_per_batch ? 1 : 0, eps);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 4;
}
