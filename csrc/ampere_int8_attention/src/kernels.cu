// AmpereInt8Attention kernels for sm86. The arithmetic is python/ampere_int8_attention/reference.py.
//
//   stats_kernel   per (batch, head, channel) partial sums of q, k, v and extremes of v, per token slice
//   prep_kernel    one warp per token row: Q and K centred, Hadamard-rotated (in registers), INT8 per row;
//                  the exact mean term as a per-key bias; V per token in INT8, transposed (INT8 PV) or centred and
//                  scaled by a power of two into fp16 (fp16 PV)
//   attn_kernel    fp16 PV (default): 4 warps x 32 query rows; per key block: S = Qi Ki^T on INT8 tensor cores
//                  (m16n8k32), online softmax in exp2, P in fp16, PV on fp16 tensor cores with fp16 accumulation
//                  inside the block (m16n8k16); K/V tiles double-buffered with cp.async
//   hp_kernel      the heads beyond the INT8 range, in the input dtype with fp32 accumulation
//   attn_i8.cu     the attention kernel with PV on INT8 tensor cores (AIA_PV=i8)
#include "device.cuh"

#include <cmath>
#include <type_traits>

namespace aia {
namespace {

constexpr int kWarps = 8;  // the preparation kernel's warps per block
#ifndef AIA_WARPS
#define AIA_WARPS 4  // attention: warps per CTA
#endif
#ifndef AIA_MT
#define AIA_MT 2  // attention: m16 tiles (16 query rows each) per warp
#endif
constexpr int kPrepRowsPerWarp = 8;

__host__ __device__ inline size_t align256(size_t x) { return (x + 255) & ~size_t(255); }

// ------------------------------------------------------------------------------------------------ statistics

// grid (kStatSlices, Hq + Hkv, B), 256 threads: 16 row lanes x 16 column groups of 8 channels.
template <typename T>
__global__ void __launch_bounds__(256) stats_kernel(Dims d, const T *q, const T *k, const T *v, Buffers w) {
    const int slice = blockIdx.x, hh = blockIdx.y, b = blockIdx.z;
    const int lane_row = threadIdx.x >> 4, cg = threadIdx.x & 15;
    const bool is_q = hh < d.hq;
    const int h = is_q ? hh : hh - d.hq;
    const int n = is_q ? d.nq : d.nkv;
    const int chunk = (n + kStatSlices - 1) / kStatSlices;
    const int t0 = slice * chunk, t1 = min(n, t0 + chunk);
    float s0[8], s1[8], mx[8], mn[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { s0[i] = 0.f; s1[i] = 0.f; mx[i] = -AIA_INF; mn[i] = AIA_INF; }
    float x[8];
    if (is_q) {
        const T *base = q + b * d.qs[0] + h * d.qs[2] + cg * 8;
        for (int t = t0 + lane_row; t < t1; t += 16) {
            load8(base + t * d.qs[1], x);
#pragma unroll
            for (int i = 0; i < 8; ++i) s0[i] += x[i];
        }
    } else {
        const T *kb = k + b * d.ks[0] + h * d.ks[2] + cg * 8;
        const T *vb = v + b * d.vs[0] + h * d.vs[2] + cg * 8;
        for (int t = t0 + lane_row; t < t1; t += 16) {
            load8(kb + t * d.ks[1], x);
#pragma unroll
            for (int i = 0; i < 8; ++i) s0[i] += x[i];
            load8(vb + t * d.vs[1], x);
#pragma unroll
            for (int i = 0; i < 8; ++i) { s1[i] += x[i]; mx[i] = fmaxf(mx[i], x[i]); mn[i] = fminf(mn[i], x[i]); }
        }
    }
    __shared__ float red[4][16][D + 1];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        red[0][lane_row][cg * 8 + i] = s0[i];
        red[1][lane_row][cg * 8 + i] = s1[i];
        red[2][lane_row][cg * 8 + i] = mx[i];
        red[3][lane_row][cg * 8 + i] = mn[i];
    }
    __syncthreads();
    if (threadIdx.x < D) {
        const int c = threadIdx.x;
        float a = 0.f, bsum = 0.f, hi = -AIA_INF, lo = AIA_INF;
        for (int r = 0; r < 16; ++r) {
            a += red[0][r][c];
            bsum += red[1][r][c];
            hi = fmaxf(hi, red[2][r][c]);
            lo = fminf(lo, red[3][r][c]);
        }
        if (is_q) {
            w.qpart[((size_t(b) * kStatSlices + slice) * d.hq + h) * D + c] = a;
        } else {
            float *p = w.kvpart + (size_t(b) * kStatSlices + slice) * 4 * d.hkv * D;
            p[(0 * d.hkv + h) * D + c] = a;
            p[(1 * d.hkv + h) * D + c] = bsum;
            p[(2 * d.hkv + h) * D + c] = hi;
            p[(3 * d.hkv + h) * D + c] = lo;
        }
    }
}

// ------------------------------------------------------------------------------------------------ preparation

// x (4 values per lane, element 4 * lane + j) -> x H, H the orthonormal Sylvester Hadamard matrix of order 128.
__device__ inline void hadamard128(float *x, int lane) {
    float a, b;
    a = x[0]; b = x[1]; x[0] = a + b; x[1] = a - b;  // stride 1
    a = x[2]; b = x[3]; x[2] = a + b; x[3] = a - b;
    a = x[0]; b = x[2]; x[0] = a + b; x[2] = a - b;  // stride 2
    a = x[1]; b = x[3]; x[1] = a + b; x[3] = a - b;
#pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {               // strides 4 .. 64: partner lane ^ m
        const bool upper = lane & m;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float other = __shfl_xor_sync(0xffffffffu, x[j], m);
            x[j] = upper ? other - x[j] : x[j] + other;
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] *= 0.08838834764831845f;  // 1 / sqrt(128)
}

// INT8 PV: position k (0..63) of V^T in a 64-key block holds key i8_key(k), so that the m16n8k32 A fragment of P a
// thread needs (keys 4 (lane % 4) + 0..3 and + 16) is exactly what its QK accumulators hold (keys 8 nt + 2 (lane % 4)
// + 0..1): P goes from the scores to the PV MMA without leaving the thread.
__host__ __device__ inline int i8_key(int k) {
    const int half = (k >> 4) & 1, tig = (k >> 2) & 3, j = k & 3;
    return (k & 32) + 8 * (2 * half + (j >> 1)) + 2 * tig + (j & 1);
}

// Row quantisation shared by Q and K: returns the scale; writes 4 INT8 values packed in one word.
__device__ inline float quantize_row(const float *x, int8_t *dst, int lane) {
    float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    amax = warp_max(amax);
    const float s = fmaxf(amax / 127.0f, 1e-20f);
    char4 packed;
    packed.x = static_cast<signed char>(floorf(x[0] / s + 0.5f));
    packed.y = static_cast<signed char>(floorf(x[1] / s + 0.5f));
    packed.z = static_cast<signed char>(floorf(x[2] / s + 0.5f));
    packed.w = static_cast<signed char>(floorf(x[3] / s + 0.5f));
    reinterpret_cast<char4 *>(dst)[lane] = packed;
    return s;
}

// grid (ceil(max(Nq, Nkv) / rows per block), Hq, B * 3), 256 threads; blockIdx.z % 3: 0 = Q, 1 = K, 2 = V.
template <typename T>
__global__ void __launch_bounds__(256) prep_kernel(Dims d, const T *q, const T *k, const T *v, Buffers w) {
    const int which = blockIdx.z % 3, b = blockIdx.z / 3, h = blockIdx.y;
    const int rep = d.hq / d.hkv;
    if (which != 0 && h >= d.hkv) return;
    const int n = which == 0 ? d.nq : d.nkv;
    const int row0 = blockIdx.x * (kWarps * kPrepRowsPerWarp);
    if (row0 >= n) return;
    __shared__ float mean[kMaxGroup + 1][D];  // [0]: this tensor's mean; K: [1 + r] = qbar of query head h * rep + r
    __shared__ float cvs[D];
    const int c = threadIdx.x;
    if (c < D) {
        if (which == 0) {
            float a = 0.f;
            for (int s = 0; s < kStatSlices; ++s) a += w.qpart[((size_t(b) * kStatSlices + s) * d.hq + h) * D + c];
            mean[0][c] = a / d.nq;
        } else {
            float sum = 0.f, hi = -AIA_INF, lo = AIA_INF;
            for (int s = 0; s < kStatSlices; ++s) {
                const float *p = w.kvpart + (size_t(b) * kStatSlices + s) * 4 * d.hkv * D;
                if (which == 1) {
                    sum += p[(0 * d.hkv + h) * D + c];
                } else {
                    sum += p[(1 * d.hkv + h) * D + c];
                    hi = fmaxf(hi, p[(2 * d.hkv + h) * D + c]);
                    lo = fminf(lo, p[(3 * d.hkv + h) * D + c]);
                }
            }
            const float m = sum / d.nkv;
            mean[0][c] = m;
            if (which == 1) {
                for (int r = 0; r < rep; ++r) {
                    float a = 0.f;
                    for (int s = 0; s < kStatSlices; ++s)
                        a += w.qpart[((size_t(b) * kStatSlices + s) * d.hq + h * rep + r) * D + c];
                    mean[1 + r][c] = a / d.nq;
                }
            } else {
                const float amp = fmaxf(hi - m, m - lo);
                // fp16 PV: V centred and scaled by a power of two per channel (INT8 PV: V per token, no channel scale)
                const float cv = exp2f(ceilf(log2f(fmaxf(amp, 1e-20f) / 8.0f)));
                cvs[c] = cv;
                if (blockIdx.x == 0) {
                    w.vbar[(size_t(b) * d.hkv + h) * D + c] = m;
                    w.cv[(size_t(b) * d.hkv + h) * D + c] = cv;
                }
            }
        }
    }
    __shared__ int8_t vtile[kWarps * kPrepRowsPerWarp][D + 4];  // INT8 PV: this block's V rows before the transpose
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t n64 = (d.nkv + kI8Block - 1) / kI8Block * kI8Block;
    float *kcf = reinterpret_cast<float *>(w.kc);
    float x[4];
    float row_norm = 0.f;  // largest centred row norm seen by this warp (Q and K)
    for (int i = 0; i < kPrepRowsPerWarp; ++i) {
        const int t = row0 + warp * kPrepRowsPerWarp + i;
        if (t >= n) break;
        if (which == 0) {
            load4(q + b * d.qs[0] + t * d.qs[1] + h * d.qs[2] + lane * 4, x);
#pragma unroll
            for (int j = 0; j < 4; ++j) x[j] -= mean[0][lane * 4 + j];
            row_norm = fmaxf(row_norm, warp_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]));
            hadamard128(x, lane);
            const size_t row = (size_t(b) * d.hq + h) * d.nq + t;
            const float s = quantize_row(x, w.qi + row * D, lane);
            if (lane == 0) w.sq[row] = s * d.mul;
        } else if (which == 1) {
            load4(k + b * d.ks[0] + t * d.ks[1] + h * d.ks[2] + lane * 4, x);
#pragma unroll
            for (int j = 0; j < 4; ++j) x[j] -= mean[0][lane * 4 + j];
            for (int r = 0; r < rep; ++r) {
                float part = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) part += x[j] * mean[1 + r][lane * 4 + j];
                part = warp_sum(part);
                if (lane != 0) continue;
                if (d.pv_i8) kcf[((size_t(b) * d.hq + h * rep + r) * n64 + t) * 4 + 2] = part * d.mul;
                else w.bias[(size_t(b) * d.hq + h * rep + r) * d.nkv + t] = part * d.mul;
            }
            row_norm = fmaxf(row_norm, warp_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]));
            hadamard128(x, lane);
            const size_t row = (size_t(b) * d.hkv + h) * d.nkv + t;
            const float s = quantize_row(x, w.ki + row * D, lane);
            if (!d.pv_i8) {
                if (lane == 0) w.sk[row] = s;
            } else if (lane < rep) {  // the key's scale, and the magic-number offset the attention kernel subtracts
                float *e = kcf + ((size_t(b) * d.hq + h * rep + lane) * n64 + t) * 4;
                e[0] = s;
                e[1] = -12582912.0f * s;
            }
        } else if (d.pv_i8) {
            // V = s[token] * vq, not centred: rows staged in shared memory, written transposed after the loop
            load4(v + b * d.vs[0] + t * d.vs[1] + h * d.vs[2] + lane * 4, x);
            float amax = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(x[j]));
            const float s = fmaxf(warp_max(amax) / 127.0f, 1e-30f);
            char4 packed;
            packed.x = static_cast<signed char>(floorf(x[0] / s + 0.5f));
            packed.y = static_cast<signed char>(floorf(x[1] / s + 0.5f));
            packed.z = static_cast<signed char>(floorf(x[2] / s + 0.5f));
            packed.w = static_cast<signed char>(floorf(x[3] / s + 0.5f));
            *reinterpret_cast<char4 *>(&vtile[warp * kPrepRowsPerWarp + i][lane * 4]) = packed;
            if (lane == 0) w.vs[(size_t(b) * d.hkv + h) * n64 + t] = make_float2(log2f(s), 1.0f / s);
        } else {
            load4(v + b * d.vs[0] + t * d.vs[1] + h * d.vs[2] + lane * 4, x);
            __half2 lo2 = __floats2half2_rn((x[0] - mean[0][lane * 4 + 0]) / cvs[lane * 4 + 0],
                                            (x[1] - mean[0][lane * 4 + 1]) / cvs[lane * 4 + 1]);
            __half2 hi2 = __floats2half2_rn((x[2] - mean[0][lane * 4 + 2]) / cvs[lane * 4 + 2],
                                            (x[3] - mean[0][lane * 4 + 3]) / cvs[lane * 4 + 3]);
            const size_t row = (size_t(b) * d.hkv + h) * d.nkv + t;
            uint2 packed;
            packed.x = *reinterpret_cast<uint32_t *>(&lo2);
            packed.y = *reinterpret_cast<uint32_t *>(&hi2);
            reinterpret_cast<uint2 *>(w.vh + row * D)[lane] = packed;
        }
    }
    if (which == 2 && d.pv_i8) {  // V^T: one row of Nkv64 bytes per channel, keys permuted within each 32 (i8_key)
        __syncthreads();
        int8_t *dst = w.vt + (size_t(b) * d.hkv + h) * D * n64 + row0;
        for (int i = threadIdx.x; i < D * 16; i += 256) {
            const int c = i >> 4, k4 = (i & 15) * 4;  // channel, first of four positions
            char4 o;
            o.x = vtile[i8_key(k4 + 0)][c];
            o.y = vtile[i8_key(k4 + 1)][c];
            o.z = vtile[i8_key(k4 + 2)][c];
            o.w = vtile[i8_key(k4 + 3)][c];
            *reinterpret_cast<char4 *>(dst + size_t(c) * n64 + k4) = o;
        }
    }
    if (which != 2 && lane == 0 && row_norm > 0.f) {  // non-negative floats order like their bit patterns
        int *dst = reinterpret_cast<int *>(which == 0 ? w.qmax + size_t(b) * d.hq + h : w.kmax + size_t(b) * d.hkv + h);
        atomicMax(dst, __float_as_int(sqrtf(row_norm)));
    }
}

// ------------------------------------------------------------------------------------------------ attention

template <int BN, int ROWS>
struct Smem {
    int8_t q[ROWS * D];
    int8_t k[2][BN * D];
    __half v[2][BN * D];
    float sk[2][BN];
    float bias[2][BN];
};

// WARPS warps x MT m16 tiles (16 * MT query rows) per warp; key blocks of BN. Each K/V fragment loaded from shared
// memory feeds the MT tiles of its warp. O lives in fp16 registers; each block's PV is accumulated apart and added
// once (O * alpha + PV); the row sums come from the tensor core (P times a column of ones), rounded like PV.
template <int BN, int WARPS, int MT, typename T>
__global__ void __launch_bounds__(WARPS * 32, 1) attn_kernel(Dims d, Buffers w, T *out) {
    constexpr int BM = 16 * MT * WARPS, THREADS = WARPS * 32;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem<BN, BM> &sm = *reinterpret_cast<Smem<BN, BM> *>(smem_raw);
    const int m0 = blockIdx.x * BM, h = blockIdx.y, b = blockIdx.z;
    if (escalated(d, w, b, h)) return;  // hp_kernel takes this head
    const int rep = d.hq / d.hkv, g = h / rep;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int8_t *qi = w.qi + (size_t(b) * d.hq + h) * d.nq * D;
    const int8_t *ki = w.ki + (size_t(b) * d.hkv + g) * d.nkv * D;
    const __half *vh = reinterpret_cast<const __half *>(w.vh) + (size_t(b) * d.hkv + g) * d.nkv * D;
    const float *sk = w.sk + (size_t(b) * d.hkv + g) * d.nkv;
    const float *bias = w.bias + (size_t(b) * d.hq + h) * d.nkv;

    for (int i = tid; i < BM * 8; i += THREADS) {
        const int r = i >> 3, c = i & 7;
        cp_async16(sm.q + r * D + swz(r, c) * 16, qi + size_t(min(m0 + r, d.nq - 1)) * D + c * 16, m0 + r < d.nq);
    }
    // K, V and the per-key scalars of one block: each thread copies fixed 16-byte chunks; rows past Nkv (last block
    // only) are zero-filled
    constexpr int KCH = BN * 8 / THREADS, VCH = BN * 16 / THREADS;
    static_assert(BN * 8 % THREADS == 0 && BN * 16 % THREADS == 0 && 2 * BN <= THREADS, "tile/thread mismatch");
    auto load_kv = [&](int buf, int n0, bool edge) {
#pragma unroll
        for (int j = 0; j < KCH; ++j) {
            const int i = tid + j * THREADS, r = i >> 3, c = i & 7;
            const bool ok = !edge || n0 + r < d.nkv;
            cp_async16(sm.k[buf] + r * D + swz(r, c) * 16, ki + size_t(ok ? n0 + r : 0) * D + c * 16, ok);
        }
#pragma unroll
        for (int j = 0; j < VCH; ++j) {
            const int i = tid + j * THREADS, r = i >> 4, c = i & 15;
            const bool ok = !edge || n0 + r < d.nkv;
            cp_async16(sm.v[buf] + r * D + swz(r, c) * 8, vh + size_t(ok ? n0 + r : 0) * D + c * 8, ok);
        }
        if (tid < 2 * BN) {
            const int r = tid % BN;
            const bool ok = !edge || n0 + r < d.nkv;
            if (tid < BN) cp_async4(&sm.sk[buf][r], sk + (ok ? n0 + r : 0), ok);
            else cp_async4(&sm.bias[buf][r], bias + (ok ? n0 + r : 0), ok);
        }
    };
    load_kv(0, 0, BN > d.nkv);
    cp_async_commit();

    // rows of this thread: per tile mt, lane / 4 and lane / 4 + 8
    const int gr = lane >> 2, gc = (lane & 3) * 2, l7 = lane & 7, j8 = lane >> 3;
    const int wrow = warp * 16 * MT;
    float sqv[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int row = m0 + wrow + mt * 16 + gr + hh * 8;
            sqv[mt][hh] = row < d.nq ? w.sq[(size_t(b) * d.hq + h) * d.nq + row] : 0.f;
        }
    const int k_off0 = l7 * D + ((0 + j8) ^ l7) * 16, k_off1 = l7 * D + ((4 + j8) ^ l7) * 16;
    const int v_row = ((j8 & 1) * 8 + l7) * D;

    __half2 o[MT][D / 8][2];  // [.][.][0]: row lane/4, [1]: row lane/4 + 8; columns nt*8 + gc, +1
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int i = 0; i < D / 8; ++i) o[mt][i][0] = o[mt][i][1] = __float2half2_rn(0.f);
    const uint32_t ones[2] = {0x3C003C00u, 0x3C003C00u};  // half2(1, 1)
    float m[MT][2], l[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) m[mt][0] = m[mt][1] = -AIA_INF, l[mt][0] = l[mt][1] = 0.f;
    uint32_t qf[MT][4][4];

    auto step = [&](int buf, int n0, auto masked) {
        constexpr bool MASK = decltype(masked)::value;
        const int8_t *kb = sm.k[buf];
        int s[MT][BN / 8][4];
#pragma unroll
        for (int nt = 0; nt < BN / 8; ++nt) {
            uint32_t kf0[4], kf1[4];
            ldmatrix_x4(kf0, kb + nt * 8 * D + k_off0);
            ldmatrix_x4(kf1, kb + nt * 8 * D + k_off1);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                s[mt][nt][0] = s[mt][nt][1] = s[mt][nt][2] = s[mt][nt][3] = 0;
                mma_s8(s[mt][nt], qf[mt][0], kf0);
                mma_s8(s[mt][nt], qf[mt][1], kf0 + 2);
                mma_s8(s[mt][nt], qf[mt][2], kf1);
                mma_s8(s[mt][nt], qf[mt][3], kf1 + 2);
            }
        }
        uint32_t pf[MT][BN / 16][4];
        __half2 al[MT][2];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            float f[BN / 8][4];
            float mx0 = -AIA_INF, mx1 = -AIA_INF;
#pragma unroll
            for (int nt = 0; nt < BN / 8; ++nt) {
                const float2 skc = *reinterpret_cast<const float2 *>(&sm.sk[buf][nt * 8 + gc]);
                const float2 bc = *reinterpret_cast<const float2 *>(&sm.bias[buf][nt * 8 + gc]);
                f[nt][0] = fmaf(exact_i2f(s[mt][nt][0]) * skc.x, sqv[mt][0], bc.x);
                f[nt][1] = fmaf(exact_i2f(s[mt][nt][1]) * skc.y, sqv[mt][0], bc.y);
                f[nt][2] = fmaf(exact_i2f(s[mt][nt][2]) * skc.x, sqv[mt][1], bc.x);
                f[nt][3] = fmaf(exact_i2f(s[mt][nt][3]) * skc.y, sqv[mt][1], bc.y);
                if (MASK) {
                    const int col = n0 + nt * 8 + gc;
                    if (col >= d.nkv) f[nt][0] = f[nt][2] = -AIA_INF;
                    if (col + 1 >= d.nkv) f[nt][1] = f[nt][3] = -AIA_INF;
                }
                mx0 = fmaxf(mx0, fmaxf(f[nt][0], f[nt][1]));
                mx1 = fmaxf(mx1, fmaxf(f[nt][2], f[nt][3]));
            }
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
            const float mn0 = fmaxf(m[mt][0], mx0), mn1 = fmaxf(m[mt][1], mx1);
            const float a0 = fast_exp2(m[mt][0] - mn0), a1 = fast_exp2(m[mt][1] - mn1);
            al[mt][0] = __float2half2_rn(a0);
            al[mt][1] = __float2half2_rn(a1);
            m[mt][0] = mn0;
            m[mt][1] = mn1;
#pragma unroll
            for (int nt = 0; nt < BN / 8; ++nt) {
                const __half2 pa = fast_exp2_h2(__floats2half2_rn(f[nt][0] - mn0, f[nt][1] - mn0));
                const __half2 pb = fast_exp2_h2(__floats2half2_rn(f[nt][2] - mn1, f[nt][3] - mn1));
                pf[mt][nt >> 1][(nt & 1) * 2 + 0] = *reinterpret_cast<const uint32_t *>(&pa);
                pf[mt][nt >> 1][(nt & 1) * 2 + 1] = *reinterpret_cast<const uint32_t *>(&pb);
            }
            uint32_t ls[2] = {0u, 0u};  // every column of P x ones is the row sum: each thread gets both rows' sums
#pragma unroll
            for (int kk = 0; kk < BN / 16; ++kk) mma_f16(ls, pf[mt][kk], ones);
            l[mt][0] = l[mt][0] * a0 + __low2float(*reinterpret_cast<const __half2 *>(&ls[0]));
            l[mt][1] = l[mt][1] * a1 + __low2float(*reinterpret_cast<const __half2 *>(&ls[1]));
        }
        // PV of the block in a fresh fp16 accumulator (value columns outermost, so it lives for one pair of 8-column
        // tiles), then O = O * alpha + PV in one fp16 rounding: O accumulated straight in the mma rounds the whole O
        // every 8 keys and loses 2-3x accuracy on long sequences (measured on 8.4k-token image-edit attention).
        const __half *vb = sm.v[buf];
#pragma unroll
        for (int nt = 0; nt < D / 8; nt += 2) {
            uint32_t pv[MT][2][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) pv[mt][0][0] = pv[mt][0][1] = pv[mt][1][0] = pv[mt][1][1] = 0u;
            const int chunk = ((nt + (j8 >> 1)) ^ l7) * 8;
#pragma unroll
            for (int kk = 0; kk < BN / 16; ++kk) {
                uint32_t vf[4];
                ldmatrix_x4_trans(vf, vb + kk * 16 * D + v_row + chunk);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    mma_f16(pv[mt][0], pf[mt][kk], vf);
                    mma_f16(pv[mt][1], pf[mt][kk], vf + 2);
                }
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    o[mt][nt + t][0] = __hfma2(o[mt][nt + t][0], al[mt][0], *reinterpret_cast<const __half2 *>(&pv[mt][t][0]));
                    o[mt][nt + t][1] = __hfma2(o[mt][nt + t][1], al[mt][1], *reinterpret_cast<const __half2 *>(&pv[mt][t][1]));
                }
        }
    };

    const int n_tiles = (d.nkv + BN - 1) / BN;
    for (int it = 0; it < n_tiles; ++it) {
        const int buf = it & 1, n0 = it * BN;
        if (it + 1 < n_tiles) load_kv(buf ^ 1, n0 + BN, n0 + 2 * BN > d.nkv);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        if (it == 0) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int r = wrow + mt * 16 + l7 + (j8 & 1) * 8, c = ks * 2 + (j8 >> 1);
                    ldmatrix_x4(qf[mt][ks], sm.q + r * D + swz(r, c) * 16);
                }
        }
        if (n0 + BN <= d.nkv) step(buf, n0, std::false_type{});
        else step(buf, n0, std::true_type{});
        __syncthreads();  // the buffer read here is refilled by the next iteration's prefetch
    }
    const float *cv = w.cv + (size_t(b) * d.hkv + g) * D;
    const float *vbar = w.vbar + (size_t(b) * d.hkv + g) * D;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const float inv = 1.0f / l[mt][hh];
            const int row = m0 + wrow + mt * 16 + gr + hh * 8;
            if (row >= d.nq) continue;
            T *orow = out + b * d.os[0] + size_t(row) * d.os[1] + h * d.os[2];
#pragma unroll
            for (int nt = 0; nt < D / 8; ++nt) {
                const int col = nt * 8 + gc;
                const float2 c2 = *reinterpret_cast<const float2 *>(cv + col);
                const float2 v2 = *reinterpret_cast<const float2 *>(vbar + col);
                const float2 of = __half22float2(o[mt][nt][hh]);
                orow[col] = T(of.x * inv * c2.x + v2.x);
                orow[col + 1] = T(of.y * inv * c2.y + v2.y);
            }
        }
}

template <int BN, int WARPS, int MT, typename T>
cudaError_t launch_attn(const Dims &d, const Buffers &w, void *o, cudaStream_t stream) {
    constexpr int BM = 16 * MT * WARPS;
    const size_t smem = sizeof(Smem<BN, BM>);
    cudaError_t err = cudaFuncSetAttribute(attn_kernel<BN, WARPS, MT, T>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           int(smem));
    if (err != cudaSuccess) return err;
    dim3 grid((d.nq + BM - 1) / BM, d.hq, d.batch);
    attn_kernel<BN, WARPS, MT, T><<<grid, WARPS * 32, smem, stream>>>(d, w, static_cast<T *>(o));
    return cudaGetLastError();
}


// ------------------------------------------------------------------------------------------------ high precision

template <typename T> struct Mma16;
template <> struct Mma16<__nv_bfloat16> {
    // D (f32) += A (16x16 bf16) * B (16x8 bf16)
    static __device__ inline void run(float *c, const uint32_t *a, const uint32_t *b) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                     "{%0, %1, %2, %3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
    static __device__ inline uint32_t pack(float lo, float hi) {
        __nv_bfloat162 x = __floats2bfloat162_rn(lo, hi);
        return *reinterpret_cast<uint32_t *>(&x);
    }
};
template <> struct Mma16<__half> {
    static __device__ inline void run(float *c, const uint32_t *a, const uint32_t *b) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                     "{%0, %1, %2, %3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
    static __device__ inline uint32_t pack(float lo, float hi) {
        __half2 x = __floats2half2_rn(lo, hi);
        return *reinterpret_cast<uint32_t *>(&x);
    }
};

// Plain flash attention in the input dtype with fp32 accumulation (QK and PV), for the escalated heads only:
// 4 warps x 16 query rows, key blocks of 32, straight from the caller's q/k/v strides.
constexpr int kHpWarps = 4, kHpBM = 16 * kHpWarps, kHpBN = 32;

template <typename T>
__global__ void __launch_bounds__(kHpWarps * 32) hp_kernel(Dims d, Buffers w, const T *q, const T *k, const T *v, T *out) {
    const int m0 = blockIdx.x * kHpBM, h = blockIdx.y, b = blockIdx.z;
    if (!escalated(d, w, b, h)) return;
    __shared__ __align__(16) T sq_[kHpBM * D];
    __shared__ __align__(16) T sk_[2][kHpBN * D];
    __shared__ __align__(16) T sv_[2][kHpBN * D];
    const int g = h / (d.hq / d.hkv);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const T *qb = q + b * d.qs[0] + h * d.qs[2];
    const T *kb = k + b * d.ks[0] + g * d.ks[2];
    const T *vb = v + b * d.vs[0] + g * d.vs[2];
    for (int i = tid; i < kHpBM * 16; i += kHpWarps * 32) {
        const int r = i >> 4, c = i & 15;
        const bool ok = m0 + r < d.nq;
        cp_async16(sq_ + r * D + swz(r, c) * 8, qb + (ok ? m0 + r : 0) * d.qs[1] + c * 8, ok);
    }
    auto load_kv = [&](int buf, int n0) {
        for (int i = tid; i < kHpBN * 16; i += kHpWarps * 32) {
            const int r = i >> 4, c = i & 15;
            const bool ok = n0 + r < d.nkv;
            cp_async16(sk_[buf] + r * D + swz(r, c) * 8, kb + (ok ? n0 + r : 0) * d.ks[1] + c * 8, ok);
            cp_async16(sv_[buf] + r * D + swz(r, c) * 8, vb + (ok ? n0 + r : 0) * d.vs[1] + c * 8, ok);
        }
    };
    load_kv(0, 0);
    cp_async_commit();
    const int gr = lane >> 2, gc = (lane & 3) * 2, l7 = lane & 7, j8 = lane >> 3;
    float o[D / 8][4];
#pragma unroll
    for (int i = 0; i < D / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m_a = -AIA_INF, m_b = -AIA_INF, l_a = 0.f, l_b = 0.f;
    uint32_t qf[8][4];
    const int n_tiles = (d.nkv + kHpBN - 1) / kHpBN;
    for (int it = 0; it < n_tiles; ++it) {
        const int buf = it & 1, n0 = it * kHpBN;
        if (it + 1 < n_tiles) load_kv(buf ^ 1, n0 + kHpBN);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        if (it == 0) {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int r = warp * 16 + l7 + (j8 & 1) * 8, c = ks * 2 + (j8 >> 1);
                ldmatrix_x4(qf[ks], sq_ + r * D + swz(r, c) * 8);
            }
        }
        float s[kHpBN / 8][4];
#pragma unroll
        for (int nt = 0; nt < kHpBN / 8; ++nt) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
            for (int ks = 0; ks < 8; ks += 2) {
                uint32_t kf[4];
                const int r = nt * 8 + l7, c = ks * 2 + j8;
                ldmatrix_x4(kf, sk_[buf] + r * D + swz(r, c) * 8);
                Mma16<T>::run(s[nt], qf[ks], kf);
                Mma16<T>::run(s[nt], qf[ks + 1], kf + 2);
            }
        }
        float mx_a = -AIA_INF, mx_b = -AIA_INF;
#pragma unroll
        for (int nt = 0; nt < kHpBN / 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float val = s[nt][e] * d.mul;
                if (n0 + nt * 8 + gc + (e & 1) >= d.nkv) val = -AIA_INF;
                s[nt][e] = val;
                if (e < 2) mx_a = fmaxf(mx_a, val); else mx_b = fmaxf(mx_b, val);
            }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 1));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 1));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        const float mn_a = fmaxf(m_a, mx_a), mn_b = fmaxf(m_b, mx_b);
        const float al_a = fast_exp2(m_a - mn_a), al_b = fast_exp2(m_b - mn_b);
        m_a = mn_a;
        m_b = mn_b;
        uint32_t pf[kHpBN / 16][4];
        float rs_a = 0.f, rs_b = 0.f;
#pragma unroll
        for (int nt = 0; nt < kHpBN / 8; ++nt) {
            const float p0 = fast_exp2(s[nt][0] - mn_a), p1 = fast_exp2(s[nt][1] - mn_a);
            const float p2 = fast_exp2(s[nt][2] - mn_b), p3 = fast_exp2(s[nt][3] - mn_b);
            rs_a += p0 + p1;
            rs_b += p2 + p3;
            pf[nt >> 1][(nt & 1) * 2 + 0] = Mma16<T>::pack(p0, p1);
            pf[nt >> 1][(nt & 1) * 2 + 1] = Mma16<T>::pack(p2, p3);
        }
        l_a = l_a * al_a + rs_a;
        l_b = l_b * al_b + rs_b;
#pragma unroll
        for (int nt = 0; nt < D / 8; ++nt) {
            o[nt][0] *= al_a;
            o[nt][1] *= al_a;
            o[nt][2] *= al_b;
            o[nt][3] *= al_b;
        }
#pragma unroll
        for (int nt = 0; nt < D / 8; nt += 2) {
            const int chunk = ((nt + (j8 >> 1)) ^ l7) * 8;
#pragma unroll
            for (int kk = 0; kk < kHpBN / 16; ++kk) {
                uint32_t vf[4];
                ldmatrix_x4_trans(vf, sv_[buf] + (kk * 16 + (j8 & 1) * 8 + l7) * D + chunk);
                Mma16<T>::run(o[nt], pf[kk], vf);
                Mma16<T>::run(o[nt + 1], pf[kk], vf + 2);
            }
        }
        __syncthreads();
    }
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 1);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 1);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
    const int row_a = m0 + warp * 16 + gr, row_b = row_a + 8;
    T *oa = out + b * d.os[0] + size_t(row_a) * d.os[1] + h * d.os[2];
    T *ob = out + b * d.os[0] + size_t(row_b) * d.os[1] + h * d.os[2];
    const float ia = 1.0f / l_a, ib = 1.0f / l_b;
#pragma unroll
    for (int nt = 0; nt < D / 8; ++nt) {
        const int col = nt * 8 + gc;
        if (row_a < d.nq) {
            oa[col] = T(o[nt][0] * ia);
            oa[col + 1] = T(o[nt][1] * ia);
        }
        if (row_b < d.nq) {
            ob[col] = T(o[nt][2] * ib);
            ob[col + 1] = T(o[nt][3] * ib);
        }
    }
}

template <typename T>
cudaError_t launch_hp(const Dims &d, const Buffers &w, const T *q, const T *k, const T *v, T *o, cudaStream_t stream) {
    dim3 grid((d.nq + kHpBM - 1) / kHpBM, d.hq, d.batch);
    hp_kernel<T><<<grid, kHpWarps * 32, 0, stream>>>(d, w, q, k, v, o);
    return cudaGetLastError();
}

template <typename T>
cudaError_t launch_typed(const Dims &d, const void *q, const void *k, const void *v, void *o, const Buffers &w,
                         int block_n, cudaStream_t stream) {
    const T *qt = static_cast<const T *>(q), *kt = static_cast<const T *>(k), *vt = static_cast<const T *>(v);
    cudaMemsetAsync(w.qmax, 0, size_t(d.batch) * (d.hq + d.hkv) * 4, stream);
    stats_kernel<T><<<dim3(kStatSlices, d.hq + d.hkv, d.batch), 256, 0, stream>>>(d, qt, kt, vt, w);
    const int rows = kWarps * kPrepRowsPerWarp;
    prep_kernel<T><<<dim3((max(d.nq, d.nkv) + rows - 1) / rows, d.hq, d.batch * 3), 256, 0, stream>>>(d, qt, kt, vt, w);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    err = d.pv_i8 ? launch_attn_i8<T>(d, w, o, stream)
          : block_n == 32 ? launch_attn<32, AIA_WARPS, AIA_MT, T>(d, w, o, stream)
                          : launch_attn<64, AIA_WARPS, AIA_MT, T>(d, w, o, stream);
    if (err != cudaSuccess) return err;
    return launch_hp<T>(d, w, qt, kt, vt, static_cast<T *>(o), stream);
}

}  // namespace

size_t workspace_layout(const Dims &d, void *base, Buffers *out) {
    const size_t B = d.batch;
    size_t off = 0;
    auto take = [&](size_t bytes) {
        const size_t at = off;
        off = align256(off + bytes);
        return base ? static_cast<unsigned char *>(base) + at : nullptr;
    };
    Buffers w = {};
    w.qi = reinterpret_cast<int8_t *>(take(B * d.hq * d.nq * D));
    w.ki = reinterpret_cast<int8_t *>(take(B * d.hkv * d.nkv * D));
    w.sq = reinterpret_cast<float *>(take(B * d.hq * d.nq * 4));
    if (d.pv_i8) {
        const size_t n64 = (d.nkv + kI8Block - 1) / kI8Block * kI8Block;
        w.vt = reinterpret_cast<int8_t *>(take(B * d.hkv * D * n64));
        w.kc = reinterpret_cast<float4 *>(take(B * d.hq * n64 * 16));
        w.vs = reinterpret_cast<float2 *>(take(B * d.hkv * n64 * 8));
    } else {
        w.vh = reinterpret_cast<uint16_t *>(take(B * d.hkv * d.nkv * D * 2));
        w.sk = reinterpret_cast<float *>(take(B * d.hkv * d.nkv * 4));
        w.bias = reinterpret_cast<float *>(take(B * d.hq * d.nkv * 4));
    }
    w.vbar = reinterpret_cast<float *>(take(B * d.hkv * D * 4));
    w.cv = reinterpret_cast<float *>(take(B * d.hkv * D * 4));
    w.qpart = reinterpret_cast<float *>(take(B * kStatSlices * d.hq * D * 4));
    w.kvpart = reinterpret_cast<float *>(take(B * kStatSlices * 4 * d.hkv * D * 4));
    w.qmax = reinterpret_cast<float *>(take(B * (d.hq + d.hkv) * 4));
    w.kmax = w.qmax ? w.qmax + B * d.hq : nullptr;
    if (out) *out = w;
    return off;
}

cudaError_t launch(const Dims &d, const void *q, const void *k, const void *v, void *o, const Buffers &w,
                   int block_n, cudaStream_t stream) {
    return d.bf16 ? launch_typed<__nv_bfloat16>(d, q, k, v, o, w, block_n, stream)
                  : launch_typed<__half>(d, q, k, v, o, w, block_n, stream);
}

}  // namespace aia
