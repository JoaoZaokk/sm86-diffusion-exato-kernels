#ifndef SM86_DIFFUSION_EXATO_H
#define SM86_DIFFUSION_EXATO_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bit-exact SM86 (and SM80+ compatible) diffusion kernel library — pure C ABI, zero libtorch dependency.
 * All functions return 0 on success, non-zero on invalid argument or CUDA launch error.
 * Stream pointer is a cudaStream_t (NULL = default stream).
 * dtype codes: 0 = fp16 (__half), 1 = bf16 (__nv_bfloat16).
 */

/* ConvRot-256 INT8 rowwise quantizer with optional fused activations (compiled with --use_fast_math). */
int de_quant_convrot256(
    const void* x, int8_t* q, float* scales,
    int64_t M, int64_t K, int dtype, int act, int stoch, uint64_t seed, void* stream);

/* Two-pointer fused activation + ConvRot-256 INT8 rowwise quantizer (bf16 only).
 * act = 3: swiglu2 (bf16(bf16(silu(a)) * b)); act = 4: sigmoid_gate (bf16(a * bf16(sigmoid(b)))). */
int de_quant_convrot256_pair(
    const void* a, const void* b, int8_t* q, float* scales,
    int64_t M, int64_t K, int act, void* stream);

/* Fused RMSNorm + adaLN + ConvRot-256 + INT8 rowwise producer (Krea2/MOSS; compiled with --use_fast_math).
 * x: (M, K); scale/shift: (R, K) with M % R == 0; q: (M, K) int8; scales: (M,) fp32. */
int de_rmsnorm_adaln_quant256(
    const void* x, const void* scale, const void* shift, int8_t* q, float* scales,
    int64_t M, int64_t K, int64_t R, float eps, int dtype, void* stream);

/* Fused QK-RMSNorm + RoPE for head_dim=128 bf16 contiguous [B, L, H*128] (no --use_fast_math). */
int de_qk_rmsrope(
    const void* x, const float* freqs, const float* gamma, void* out,
    int64_t B, int64_t L, int64_t heads, int64_t fbatch, float eps, int modo, void* stream);

/* Strided fused QK-RMSNorm + RoPE for head_dim=128 bf16 [B, L, C] with tok_stride >= heads*128 (FLUX.2). */
int de_qk_rmsrope_strided(
    const void* x, const float* freqs, const float* gamma, void* out,
    int64_t B, int64_t L, int64_t heads, int64_t tok_stride, int64_t fbatch, float eps, int modo, void* stream);

/* Fused silu(mlp[:m2]) * mlp[m2:] written directly into concat([attn, mlp_out], dim=-1) (FLUX.2; no --use_fast_math). */
int de_silu_cat(
    const void* attn, int64_t attn_stride, const void* mlp, int64_t mlp_stride, void* out,
    int64_t B, int64_t L, int hid, int m2, void* stream);

/* Fused RMSNorm(3840) + tanh_gate * norm(y) + x residual (Z-Image; explicit PTX rounding, no --use_fast_math). */
int de_pos_gate_res(
    const void* x, const void* y, const void* w, const void* tg, void* out,
    int64_t B, int64_t L, int tg_per_batch, float eps, int sq, void* stream);

/* Fused RMSNorm(3840) + (1 + scale) + ConvRot-256 + INT8 producer (Z-Image; compiled with --use_fast_math). */
int de_pre_mod_quant(
    const void* x, const void* w, const void* scale, int8_t* q, float* s,
    int64_t B, int64_t L, int sc_per_batch, float eps, int sq, void* stream);

/* Fused LayerNorm(4096) + (1 + scale) + ConvRot-256 + INT8 producer (Qwen-Image 2.1; compiled with --use_fast_math). */
int de_prod_adaln_quant(
    const void* x, const void* scale, int8_t* q, float* s,
    int64_t B, int64_t N, int64_t R, int64_t n0, int64_t cnt, float eps, int stats, void* stream);

/* CUTLASS Sm80 data-parallel INT8 GEMM (dp_gemm.cu). Returns 0 on success. */
int dp_128x256x64_s3_sw8(const void* A, const void* B, const float* xs, const float* ws, void* D, int M, int N, int K, void* s);
int dpr_128x256x64_s3_sw16(const void* A, const void* B, const float* xs, const float* ws, const void* rs, const void* res, void* D, int M, int N, int K, void* s);

/* Library ABI version: (major << 16) | minor. */
uint32_t de_api_version(void);

#ifdef __cplusplus
}
#endif

#endif
