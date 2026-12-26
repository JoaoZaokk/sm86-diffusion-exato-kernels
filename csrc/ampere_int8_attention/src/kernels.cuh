// Internal interface between the C API (api.cu) and the kernels (kernels.cu).
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace aia {

constexpr int kHeadDim = 128;
constexpr int kStatSlices = 16;   // token slices of the statistics pass
constexpr int kMaxGroup = 16;     // heads_q / heads_kv

struct Dims {
    int batch, hq, hkv, nq, nkv;
    int64_t qs[3], ks[3], vs[3], os[3];  // element strides: batch, token, head
    float mul;                           // scale * log2(e)
    float range_limit;                   // heads with mul * max|q - qbar| * max|k - kbar| above it: high precision
    int bf16;
    int pv_i8;                           // PV on INT8 tensor cores (V per token, not centred), else fp16
};

constexpr int kI8Block = 64;  // key block of the INT8 PV kernel; V^T and the key constants are padded to it

// Workspace carve-up; every buffer 256-byte aligned. pv_i8 replaces vh, sk and bias by vt and kc.
struct Buffers {
    int8_t *qi, *ki;           // (B, Hq, Nq, 128), (B, Hkv, Nkv, 128)
    uint16_t *vh;              // (B, Hkv, Nkv, 128) fp16
    float *sq, *sk, *bias;     // (B, Hq, Nq) x mul, (B, Hkv, Nkv), (B, Hq, Nkv) x mul
    int8_t *vt;                // (B, Hkv, 128, Nkv64) V^T in INT8, keys permuted within each 32 (kernels.cu)
    float4 *kc;                // (B, Hq, Nkv64) per key: sk, -1.5 * 2^23 * sk, bias x mul, unused
    float2 *vs;                // (B, Hkv, Nkv64) per key: log2 s_token, 1 / s_token
    float *vbar, *cv;          // (B, Hkv, 128); pv_i8: unused
    float *qpart, *kvpart;     // (B, S, Hq, 128), (B, S, 4, Hkv, 128): sum k, sum v, max v, min v
    float *qmax, *kmax;        // (B, Hq), (B, Hkv): largest centred row norm (zeroed before each call)
};

size_t workspace_layout(const Dims &d, void *base, Buffers *out);  // base may be null: size only
cudaError_t launch(const Dims &d, const void *q, const void *k, const void *v, void *o, const Buffers &w,
                   int block_n, cudaStream_t stream);
template <typename T>  // attn_i8.cu, instantiated for __half and __nv_bfloat16
cudaError_t launch_attn_i8(const Dims &d, const Buffers &w, void *o, cudaStream_t stream);

}  // namespace aia
