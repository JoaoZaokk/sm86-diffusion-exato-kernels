// Device helpers shared by the kernels (kernels.cu, attn_i8.cu): loads, warp reductions, exponentials, cp.async,
// ldmatrix, mma, the tile swizzle and the per-head escalation test. Internal to the library.
#pragma once

#include "kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace aia {
namespace {

constexpr int D = kHeadDim;
#define AIA_INF __int_as_float(0x7f800000)

template <typename T> __device__ inline float to_float(T x);
template <> __device__ inline float to_float<__half>(__half x) { return __half2float(x); }
template <> __device__ inline float to_float<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

// 8 consecutive elements (16 bytes) as floats.
template <typename T>
__device__ inline void load8(const T *p, float *out) {
    uint4 raw = *reinterpret_cast<const uint4 *>(p);
    const T *e = reinterpret_cast<const T *>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = to_float<T>(e[i]);
}

// 4 consecutive elements (8 bytes) as floats.
template <typename T>
__device__ inline void load4(const T *p, float *out) {
    uint2 raw = *reinterpret_cast<const uint2 *>(p);
    const T *e = reinterpret_cast<const T *>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = to_float<T>(e[i]);
}

// Two consecutive outputs.
template <typename T> __device__ inline void store2(T *p, float a, float b);
template <> __device__ inline void store2<__half>(__half *p, float a, float b) {
    *reinterpret_cast<__half2 *>(p) = __floats2half2_rn(a, b);
}
template <> __device__ inline void store2<__nv_bfloat16>(__nv_bfloat16 *p, float a, float b) {
    *reinterpret_cast<__nv_bfloat162 *>(p) = __floats2bfloat162_rn(a, b);
}

__device__ inline float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

__device__ inline float warp_max(float x) {
#pragma unroll
    for (int o = 16; o; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
}

// A head whose logits can exceed the range INT8 QK resolves (measured: catastrophic heads >= 4.6e4, good heads
// <= 1.8e3 across five models) runs in high precision instead; decided per (batch, head) on the device.
__device__ inline bool escalated(const Dims &d, const Buffers &w, int b, int h) {
    const int g = h / (d.hq / d.hkv);
    return d.mul * w.qmax[size_t(b) * d.hq + h] * w.kmax[size_t(b) * d.hkv + g] > d.range_limit;
}

// 2^x with the hardware approximation (rel. error ~2^-22; -inf -> 0), as Triton's tl.exp2.
__device__ inline float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// 2^x for two fp16 lanes in one instruction (the softmax's P is fp16 anyway).
__device__ inline __half2 fast_exp2_h2(__half2 x) {
    uint32_t y, xi = *reinterpret_cast<const uint32_t *>(&x);
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(xi));
    return *reinterpret_cast<const __half2 *>(&y);
}

// int -> float, exact for |x| < 2^22 (an INT8 QK dot over 128 dims is < 127 * 127 * 128 < 2^21), on the integer and
// FMA pipes: I2F runs on the same quarter-rate unit as ex2, which the softmax already keeps busy.
__device__ inline float exact_i2f(int x) { return __int_as_float(0x4B400000 + x) - 12582912.0f; }

__device__ inline uint32_t smem_addr(const void *p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

// 16-byte asynchronous copy; zero-fills when !valid.
__device__ inline void cp_async16(void *dst, const void *src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src),
                 "r"(valid ? 16 : 0));
}

// The same with the destination already a shared-space address (computed once per thread, outside the loops).
__device__ inline void cp_async16_s(uint32_t dst, const void *src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0));
}

__device__ inline void cp_async4(void *dst, const void *src, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(smem_addr(dst)), "l"(src),
                 "r"(valid ? 4 : 0));
}

__device__ inline void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ inline void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ inline void ldmatrix_x4(uint32_t *r, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_addr(p)));
}

__device__ inline void ldmatrix_x4_s(uint32_t *r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ inline void ldmatrix_x4_trans(uint32_t *r, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_addr(p)));
}

// mbarrier (sm80): init, plain arrive, arrive when this thread's earlier cp.async complete, wait for a phase.
__device__ inline void mbar_init(uint64_t *b, int count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" ::"r"(smem_addr(b)), "r"(count) : "memory");
}
__device__ inline void mbar_arrive(uint64_t *b) {
    asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" ::"r"(smem_addr(b)) : "memory");
}
__device__ inline void mbar_arrive_cp_async(uint64_t *b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" ::"r"(smem_addr(b)) : "memory");
}
__device__ inline void mbar_wait(uint64_t *b, int parity) {
    uint32_t done = 0;
    while (!done)
        asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                     : "=r"(done)
                     : "r"(smem_addr(b)), "r"(parity)
                     : "memory");
}

__device__ inline void ldmatrix_x4_trans_s(uint32_t *r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// D (s32) += A (16x32 s8, row) * B (32x8 s8, col)
__device__ inline void mma_s8(int *c, const uint32_t *a, const uint32_t *b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// D (f16) += A (16x16 f16, row) * B (16x8 f16, col), fp16 accumulator
__device__ inline void mma_f16(uint32_t *c, const uint32_t *a, const uint32_t *b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Tile rows are split in 16-byte chunks; chunk c of row r lives at chunk c ^ (r & 7) (conflict-free ldmatrix).
__device__ inline int swz(int row, int chunk) { return chunk ^ (row & 7); }

}  // namespace
}  // namespace aia
