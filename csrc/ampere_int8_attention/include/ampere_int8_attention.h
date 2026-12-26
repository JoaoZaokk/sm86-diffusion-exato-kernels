/* AmpereInt8Attention: INT8 QK / fp16 PV attention for NVIDIA Ampere (sm86). C API, ABI version 1.1.
 *
 * Compatibility: a caller built against ABI M.n runs with any library M.m, m >= n (minor versions only add
 * functions; aia_problem never changes inside a major version). Check aia_version() >> 16 == AIA_ABI_MAJOR at load.
 *
 * Problem: out[b, i, h, :] = softmax(scale * q[b, i, h, :] . k[b, j, g, :]) over j, times v[b, j, g, :], with
 * g = h / (heads_q / heads_kv) (MHA when equal, GQA/MQA otherwise). Tensors are addressed by element strides
 * (batch, token, head); the head_dim axis must be contiguous. q, k, v and out share one dtype.
 *
 * Every call returns a status; nothing aborts the process. A problem the library cannot run returns
 * AIA_UNSUPPORTED (aia_unsupported_reason says why) and the caller falls back to another attention.
 * The library allocates nothing: the caller passes a workspace of at least aia_workspace_size() bytes.
 * Kernels run on the given CUDA stream (NULL = legacy default stream) of the current device.
 */
#ifndef AMPERE_INT8_ATTENTION_H
#define AMPERE_INT8_ATTENTION_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(AIA_BUILDING)
#    define AIA_API __declspec(dllexport)
#  else
#    define AIA_API __declspec(dllimport)
#  endif
#else
#  define AIA_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define AIA_ABI_MAJOR 1
#define AIA_ABI_MINOR 1

typedef enum {
    AIA_OK = 0,
    AIA_UNSUPPORTED = 1,          /* valid problem this build cannot run: fall back */
    AIA_INVALID_ARGUMENT = 2,     /* malformed problem or pointers */
    AIA_WORKSPACE_TOO_SMALL = 3,
    AIA_CUDA_ERROR = 4
} aia_status;

typedef enum { AIA_FP16 = 0, AIA_BF16 = 1 } aia_dtype;

typedef struct {
    int32_t struct_size;          /* sizeof(aia_problem), lets later versions append fields */
    int32_t dtype;                /* aia_dtype */
    int32_t batch, heads_q, heads_kv, seq_q, seq_kv, head_dim;
    int64_t q_stride[3], k_stride[3], v_stride[3], o_stride[3];  /* elements: batch, token, head */
    float scale;                  /* 0: 1 / sqrt(head_dim) */
    int32_t has_mask;             /* ABI 1.0: any mask is AIA_UNSUPPORTED */
} aia_problem;

AIA_API uint32_t aia_version(void);  /* (AIA_ABI_MAJOR << 16) | AIA_ABI_MINOR */
AIA_API aia_status aia_supports(int device, const aia_problem *problem);
AIA_API const char *aia_unsupported_reason(int device, const aia_problem *problem);  /* "" when supported */
AIA_API aia_status aia_workspace_size(const aia_problem *problem, size_t *bytes);
AIA_API aia_status aia_forward(const aia_problem *problem, const void *q, const void *k, const void *v, void *out,
                               void *workspace, size_t workspace_bytes, void *cuda_stream);
AIA_API const char *aia_status_string(aia_status status);
AIA_API const char *aia_last_error(void);  /* detail of this thread's last non-OK status */
/* ABI 1.1: one line for logs: version, ABI, commit, CUDA runtime, and the PV precision in force (environment
 * AIA_PV=i8 selects INT8 PV; default fp16), e.g. "ampere-int8-attention 1.0.0 (ABI 1.1, git 614c92e, CUDA 13.2,
 * sm_86); PV fp16, key block 32". */
AIA_API const char *aia_describe(void);

#ifdef __cplusplus
}
#endif

#endif
