// AmpereInt8Attention: the attention kernel with PV on INT8 tensor cores (AIA_PV=i8, opt-in; reference.py pv="i8").
//
// 8 warps x 16 query rows, key blocks of 64. Per block, with f the scores (log2 domain) and h = f + log2 s_token:
//   QK      S = Qi Ki^T on IMMA m16n8k32, accumulators started at the magic 1.5 * 2^23 (int -> float in one FFMA)
//   P'      G = the row's block maximum of h; e = 255 * 2^(h - G) in fp32, rounded to u8 straight from the accumulator
//           registers: V^T keys are stored permuted (prep_kernel, i8_key) so that a thread's QK accumulators are its
//           PV A fragment
//   PV      IMMA m16n8k32 u8 x s8 into int32 per block, per pair of 8-channel tiles
//   O, l    the running reference m is the maximum of G over the blocks (any reference normalises; this one needs one
//           exponential per score): O = O * 2^(m_old - m) + PV * 2^(G - m) / 255 (fp32),
//           l = l * 2^(m_old - m) + 2^(G - m) / 255 * sum(e / s_token)   (= sum 2^(f - m), from the unquantised e)
//   out     O / l (V carries no channel scale: v = s_token * vq)
// K, V^T and the key constants stream through a ring of 4 shared-memory stages, issued two blocks ahead, each stage with
// an mbarrier pair (loaded / read by every thread) instead of a CTA barrier: warps drift up to two blocks apart, which
// keeps the tensor pipe fed (measured 2026-10-08: barrier stalls 0.81 -> 0.004 per issue, kernel -7 % on Qwen-Image).
#include "device.cuh"

#include <type_traits>

namespace aia {
namespace {

constexpr int kWarpsI8 = 8;   // 255 registers per thread without spills; 10 and 12 warps spill (fase 22)
constexpr int kStagesI8 = 4;  // shared memory: Q 16 KB + 4 x 17.5 KB
constexpr int kAheadI8 = 2;   // blocks issued ahead; a stage is refilled once every thread has read its previous block

// D (s32) += A (16x32 u8, row) * B (32x8 s8, col)
__device__ inline void mma_u8s8(int *c, const uint32_t *a, const uint32_t *b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Accumulators start at the int bits of 1.5 * 2^23: read as a float, magic + x is exactly 1.5 * 2^23 + x for
// |x| < 2^22 (QK dots < 127^2 * 128, a block's PV < 255 * 127 * 64), so the int -> float conversion is one FFMA
// against a precomputed -1.5 * 2^23 * scale.
constexpr int kMagic = 0x4B400000;
constexpr float kMagicF = 12582912.0f;
constexpr float kLog2_255 = 7.99435343685886f;

// V^T tile rows are 64 bytes (4 chunks of 16); chunk c of row r lives at c ^ ((r >> 1) & 3), so ldmatrix over 8
// consecutive rows touches 8 distinct 16-byte bank groups.
__device__ inline int swz_vt(int row, int chunk) { return chunk ^ ((row >> 1) & 3); }

struct SmemI8 {
    uint64_t full[kStagesI8], empty[kStagesI8];  // stage loaded / stage read, by every thread
    int8_t q[16 * kWarpsI8 * D];
    int8_t k[kStagesI8][kI8Block * D];
    int8_t vt[kStagesI8][D * kI8Block];
    float4 kc[kStagesI8][kI8Block];  // sk, -1.5 * 2^23 * sk, bias x mul
    float2 vs[kStagesI8][kI8Block];  // log2 s_token, 1 / s_token
};

template <typename T>
__global__ void __launch_bounds__(kWarpsI8 * 32, 1) attn_i8_kernel(Dims d, Buffers w, T *out) {
    constexpr int BN = kI8Block, BM = 16 * kWarpsI8, THREADS = kWarpsI8 * 32, S = kStagesI8;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemI8 &sm = *reinterpret_cast<SmemI8 *>(smem_raw);
    const int m0 = blockIdx.x * BM, h = blockIdx.y, b = blockIdx.z;
    if (escalated(d, w, b, h)) return;  // hp_kernel takes this head
    const int rep = d.hq / d.hkv, g = h / rep;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t n64 = (d.nkv + BN - 1) / BN * BN;
    const int8_t *qi = w.qi + (size_t(b) * d.hq + h) * d.nq * D;
    const int8_t *ki = w.ki + (size_t(b) * d.hkv + g) * d.nkv * D;
    const int8_t *vt = w.vt + (size_t(b) * d.hkv + g) * D * n64;
    const float4 *kc = w.kc + (size_t(b) * d.hq + h) * n64;
    const float2 *vs = w.vs + (size_t(b) * d.hkv + g) * n64;
    static_assert(THREADS >= BN * 3 / 2, "key constant loads need 96 threads");

    if (tid == 0)
        for (int st = 0; st < S; ++st) {
            mbar_init(&sm.full[st], THREADS);
            mbar_init(&sm.empty[st], THREADS);
        }
    for (int i = tid; i < BM * 8; i += THREADS) {
        const int r = i >> 3, c = i & 7;
        cp_async16(sm.q + r * D + swz(r, c) * 16, qi + size_t(min(m0 + r, d.nq - 1)) * D + c * 16, m0 + r < d.nq);
    }
    cp_async_commit();

    // This thread's 16-byte chunks of every K and V^T tile (512 chunks each): fixed positions, computed once, as
    // shared-space addresses. K rows past Nkv are zero-filled; V^T and the key constants are padded to 64 keys in the
    // workspace (V^T padding is never initialised: those keys get P' = 0; their key constants are zero-filled).
    constexpr int CH = (BN * 8 + THREADS - 1) / THREADS;
    static_assert(BN * 8 == D * 4, "K and V^T tiles have the same number of chunks");
    const uint32_t s_k = smem_addr(sm.k[0]), s_vt = smem_addr(sm.vt[0]);
    constexpr uint32_t K_STAGE = BN * D, V_STAGE = D * BN;
    uint32_t k_dst[CH], v_dst[CH];
    int k_row[CH];
    const int8_t *k_src[CH], *v_src[CH];
#pragma unroll
    for (int j = 0; j < CH; ++j) {
        const int i = min(tid + j * THREADS, BN * 8 - 1);
        const int kr = i >> 3, kc8 = i & 7, vr = i >> 2, vc = i & 3;
        k_row[j] = kr;
        k_dst[j] = kr * D + swz(kr, kc8) * 16;
        k_src[j] = ki + size_t(kr) * D + kc8 * 16;
        v_dst[j] = vr * BN + swz_vt(vr, vc) * 16;
        v_src[j] = vt + size_t(vr) * n64 + vc * 16;
    }
    // block blk into stage blk % S; the stage's "full" barrier completes when every thread's copies have landed
    auto issue = [&](int blk) {
        const int st = blk % S, n0 = blk * BN;
#pragma unroll
        for (int j = 0; j < CH; ++j) {
            if (CH * THREADS != BN * 8 && tid + j * THREADS >= BN * 8) break;
            const bool ok = n0 + k_row[j] < d.nkv;
            cp_async16_s(s_k + st * K_STAGE + k_dst[j], ok ? k_src[j] + size_t(n0) * D : ki, ok);
            cp_async16_s(s_vt + st * V_STAGE + v_dst[j], v_src[j] + n0, true);
        }
        if (tid < BN) cp_async16(&sm.kc[st][tid], kc + n0 + tid, n0 + tid < d.nkv);
        else if (tid < BN + BN / 2) {
            const int j = (tid - BN) * 2;
            cp_async16(&sm.vs[st][j], vs + n0 + j, n0 + j < d.nkv);
        }
        mbar_arrive_cp_async(&sm.full[st]);
    };

    // rows of this thread: lane / 4 and lane / 4 + 8 of the warp's 16
    const int gr = lane >> 2, gc = (lane & 3) * 2, l7 = lane & 7, j8 = lane >> 3;
    const int wrow = warp * 16, row_a = m0 + wrow + gr, row_b = row_a + 8;
    const float sq_a = row_a < d.nq ? w.sq[(size_t(b) * d.hq + h) * d.nq + row_a] : 0.f;
    const float sq_b = row_b < d.nq ? w.sq[(size_t(b) * d.hq + h) * d.nq + row_b] : 0.f;
    const int k_off0 = l7 * D + ((0 + j8) ^ l7) * 16, k_off1 = l7 * D + ((4 + j8) ^ l7) * 16;
    // V^T ldmatrix: lanes 8 m .. 8 m + 7 address matrix m = channels 16 p + l7 + 8 (m >> 1), bytes 16 (2 kk + (m & 1));
    // the swizzle of rows 16 p + r depends on r only
    const int vt_row = l7 + (j8 >> 1) * 8;
    const int vt_off[2] = {vt_row * BN + swz_vt(vt_row, 0 + (j8 & 1)) * 16, vt_row * BN + swz_vt(vt_row, 2 + (j8 & 1)) * 16};

    float o[D / 8][4];  // [.][0, 1]: row a, columns nt * 8 + gc, +1; [.][2, 3]: row b
#pragma unroll
    for (int i = 0; i < D / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m_a = -AIA_INF, m_b = -AIA_INF, l_a = 0.f, l_b = 0.f;  // l: this thread's keys only until the end
    uint32_t qf[4][4];

    // One key block from stage st: QK (scores h = f + log2 s straight into registers), the row statistics, P' as u8
    // A fragments, then PV into O.
    auto block = [&](int st, int n0, auto masked) {
        constexpr bool MASK = decltype(masked)::value;
        const uint32_t kb = s_k + st * K_STAGE;
        float hv[BN / 8][4];
        float G_a = -AIA_INF, G_b = -AIA_INF;
#pragma unroll
        for (int nt = 0; nt < BN / 8; ++nt) {
            uint32_t kf0[4], kf1[4];
            ldmatrix_x4_s(kf0, kb + nt * 8 * D + k_off0);
            ldmatrix_x4_s(kf1, kb + nt * 8 * D + k_off1);
            int s4[4] = {kMagic, kMagic, kMagic, kMagic};
            mma_s8(s4, qf[0], kf0);
            mma_s8(s4, qf[1], kf0 + 2);
            mma_s8(s4, qf[2], kf1);
            mma_s8(s4, qf[3], kf1 + 2);
            const float4 ca = sm.kc[st][nt * 8 + gc], cb = sm.kc[st][nt * 8 + gc + 1];
            const float4 sv = *reinterpret_cast<const float4 *>(&sm.vs[st][nt * 8 + gc]);  // log2 s, 1/s; key + 1
            const float ba = ca.z + sv.x, bb = cb.z + sv.z;
            hv[nt][0] = fmaf(fmaf(__int_as_float(s4[0]), ca.x, ca.y), sq_a, ba);
            hv[nt][1] = fmaf(fmaf(__int_as_float(s4[1]), cb.x, cb.y), sq_a, bb);
            hv[nt][2] = fmaf(fmaf(__int_as_float(s4[2]), ca.x, ca.y), sq_b, ba);
            hv[nt][3] = fmaf(fmaf(__int_as_float(s4[3]), cb.x, cb.y), sq_b, bb);
            if (MASK) {
                const int col = n0 + nt * 8 + gc;
                if (col >= d.nkv) hv[nt][0] = hv[nt][2] = -AIA_INF;
                if (col + 1 >= d.nkv) hv[nt][1] = hv[nt][3] = -AIA_INF;
            }
            G_a = fmaxf(G_a, fmaxf(hv[nt][0], hv[nt][1]));
            G_b = fmaxf(G_b, fmaxf(hv[nt][2], hv[nt][3]));
        }
#pragma unroll
        for (int x = 1; x <= 2; x <<= 1) {
            G_a = fmaxf(G_a, __shfl_xor_sync(0xffffffffu, G_a, x));
            G_b = fmaxf(G_b, __shfl_xor_sync(0xffffffffu, G_b, x));
        }
        const float mn_a = fmaxf(m_a, G_a), mn_b = fmaxf(m_b, G_b);
        const float al_a = fast_exp2(m_a - mn_a), al_b = fast_exp2(m_b - mn_b);
        const float F_a = fast_exp2(G_a - mn_a - kLog2_255), F_b = fast_exp2(G_b - mn_b - kLog2_255);
        m_a = mn_a;
        m_b = mn_b;
        const float Ge_a = G_a - kLog2_255, Ge_b = G_b - kLog2_255;  // e = 2^(h - Ge) = 255 * 2^(h - G)
        float ls_a = 0.f, ls_b = 0.f;
        uint32_t pf[BN / 32][4];
        uint32_t u[4][4];  // int bits of 1.5 * 2^23 + round(e) of the 4 tiles of one 32-key step: the low byte is the u8
#pragma unroll
        for (int nt = 0; nt < BN / 8; ++nt) {
            float4 sv = *reinterpret_cast<const float4 *>(&sm.vs[st][nt * 8 + gc]);
            if (MASK) {  // the second key of a loaded pair may lie past Nkv, where vs is uninitialised
                const int col = n0 + nt * 8 + gc;
                if (col >= d.nkv) sv.y = 0.f;
                if (col + 1 >= d.nkv) sv.w = 0.f;
            }
            const float e0 = fast_exp2(hv[nt][0] - Ge_a), e1 = fast_exp2(hv[nt][1] - Ge_a);
            const float e2 = fast_exp2(hv[nt][2] - Ge_b), e3 = fast_exp2(hv[nt][3] - Ge_b);
            ls_a = fmaf(e1, sv.w, fmaf(e0, sv.y, ls_a));
            ls_b = fmaf(e3, sv.w, fmaf(e2, sv.y, ls_b));
            uint32_t *un = u[nt & 3];
            un[0] = __float_as_uint(e0 + kMagicF);
            un[1] = __float_as_uint(e1 + kMagicF);
            un[2] = __float_as_uint(e2 + kMagicF);
            un[3] = __float_as_uint(e3 + kMagicF);
            if ((nt & 3) == 3) {
                // A fragment of P' for keys 32 kk ..: row a / row b keys 8 nt + gc, +1 of tiles 0, 1 (regs 0, 1), 2, 3
                const int kk = nt >> 2;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int t0 = (r >> 1) * 2, e = (r & 1) * 2;
                    pf[kk][r] = __byte_perm(__byte_perm(u[t0][e], u[t0][e + 1], 0x0040),
                                            __byte_perm(u[t0 + 1][e], u[t0 + 1][e + 1], 0x0040), 0x5410);
                }
            }
        }
        l_a = fmaf(l_a, al_a, ls_a * F_a);
        l_b = fmaf(l_b, al_b, ls_b * F_b);
        // PV per pair of 8-channel tiles 2 p, 2 p + 1: O = O * alpha + acc * F (acc read as a float carries 1.5 * 2^23)
        const uint32_t vb = s_vt + st * V_STAGE;
        const float c_a = -kMagicF * F_a, c_b = -kMagicF * F_b;
#pragma unroll
        for (int p = 0; p < D / 16; ++p) {
            int acc[2][4];
#pragma unroll
            for (int t = 0; t < 2; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = kMagic;
#pragma unroll
            for (int kk = 0; kk < BN / 32; ++kk) {
                uint32_t vf[4];
                ldmatrix_x4_s(vf, vb + 16 * p * BN + vt_off[kk]);
                mma_u8s8(acc[0], pf[kk], vf);
                mma_u8s8(acc[1], pf[kk], vf + 2);
            }
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                float *on = o[2 * p + t];
                on[0] = fmaf(on[0], al_a, fmaf(__int_as_float(acc[t][0]), F_a, c_a));
                on[1] = fmaf(on[1], al_a, fmaf(__int_as_float(acc[t][1]), F_a, c_a));
                on[2] = fmaf(on[2], al_b, fmaf(__int_as_float(acc[t][2]), F_b, c_b));
                on[3] = fmaf(on[3], al_b, fmaf(__int_as_float(acc[t][3]), F_b, c_b));
            }
        }
    };

    const int n_tiles = (d.nkv + BN - 1) / BN;
    cp_async_wait<0>();
    __syncthreads();  // Q, and the mbarrier initialisation
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int r = wrow + l7 + (j8 & 1) * 8, c = ks * 2 + (j8 >> 1);
        ldmatrix_x4(qf[ks], sm.q + r * D + swz(r, c) * 16);
    }
    static_assert(S >= kAheadI8 + 2, "a refilled stage must be two blocks behind the slowest reader");
    for (int blk = 0; blk < kAheadI8 && blk < n_tiles; ++blk) issue(blk);
    for (int it = 0; it < n_tiles; ++it) {
        const int n0 = it * BN, st = it % S, nx = it + kAheadI8;
        if (nx < n_tiles) {
            if (nx >= S) mbar_wait(&sm.empty[nx % S], (nx / S - 1) & 1);  // every thread read block nx - S
            issue(nx);
        }
        mbar_wait(&sm.full[st], (it / S) & 1);
        if (n0 + BN <= d.nkv) block(st, n0, std::false_type{});
        else block(st, n0, std::true_type{});
        mbar_arrive(&sm.empty[st]);
    }
#pragma unroll
    for (int x = 1; x <= 2; x <<= 1) {
        l_a += __shfl_xor_sync(0xffffffffu, l_a, x);
        l_b += __shfl_xor_sync(0xffffffffu, l_b, x);
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const int row = hh ? row_b : row_a;
        if (row >= d.nq) continue;
        const float inv = 1.0f / (hh ? l_b : l_a);
        T *orow = out + b * d.os[0] + size_t(row) * d.os[1] + h * d.os[2];
#pragma unroll
        for (int nt = 0; nt < D / 8; ++nt) store2<T>(orow + nt * 8 + gc, o[nt][2 * hh] * inv, o[nt][2 * hh + 1] * inv);
    }
}

}  // namespace

template <typename T>
cudaError_t launch_attn_i8(const Dims &d, const Buffers &w, void *o, cudaStream_t stream) {
    const size_t smem = sizeof(SmemI8);
    cudaError_t err = cudaFuncSetAttribute(attn_i8_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
    if (err != cudaSuccess) return err;
    dim3 grid((d.nq + 16 * kWarpsI8 - 1) / (16 * kWarpsI8), d.hq, d.batch);
    attn_i8_kernel<T><<<grid, kWarpsI8 * 32, smem, stream>>>(d, w, static_cast<T *>(o));
    return cudaGetLastError();
}

template cudaError_t launch_attn_i8<__half>(const Dims &, const Buffers &, void *, cudaStream_t);
template cudaError_t launch_attn_i8<__nv_bfloat16>(const Dims &, const Buffers &, void *, cudaStream_t);

}  // namespace aia
