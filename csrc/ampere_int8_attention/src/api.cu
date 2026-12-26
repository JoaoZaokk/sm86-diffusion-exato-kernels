// C API of AmpereInt8Attention: validation, support decision, workspace, launch. No allocation, no abort.
#include "ampere_int8_attention.h"
#include "kernels.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

thread_local std::string g_last_error;
thread_local std::string g_reason;

aia_status fail(aia_status s, const std::string &msg) {
    g_last_error = msg;
    return s;
}

// Key block of the online softmax (reference.py BLOCK_N): 32; AIA_BLOCK_N=64 is an experimental override.
int block_n() {
    static const int value = [] {
        const char *e = std::getenv("AIA_BLOCK_N");
        return (e && std::atoi(e) == 64) ? 64 : 32;
    }();
    return value;
}

// AIA_PV=i8: PV on INT8 tensor cores (attn_i8.cu, reference.py pv="i8"): 11 % faster than fp16 PV on Qwen-Image,
// but 1.3-2x the median error on four of five models (inside the acceptance limits); opt-in, fp16 is the default.
bool pv_i8() {
    static const bool value = [] {
        const char *e = std::getenv("AIA_PV");
        return e && std::strcmp(e, "i8") == 0;
    }();
    return value;
}

// Structural validity; "" when the problem is well formed.
std::string malformed(const aia_problem *p) {
    if (!p) return "problem is NULL";
    if (p->struct_size < int32_t(sizeof(aia_problem))) return "struct_size smaller than ABI 1.0's aia_problem";
    if (p->batch < 1 || p->heads_q < 1 || p->heads_kv < 1 || p->seq_q < 1 || p->seq_kv < 1 || p->head_dim < 1)
        return "batch, heads, sequence lengths and head_dim must be positive";
    if (p->heads_q % p->heads_kv) return "heads_q must be a multiple of heads_kv";
    if (p->dtype != AIA_FP16 && p->dtype != AIA_BF16) return "dtype must be AIA_FP16 or AIA_BF16";
    if (!(p->scale >= 0.f) || !std::isfinite(p->scale)) return "scale must be finite and >= 0";
    return "";
}

// Why a well-formed problem cannot run here; "" when it can.
std::string unsupported(int device, const aia_problem *p) {
    char buf[160];
    if (p->has_mask) return "mask: masked attention is not implemented";
    if (p->head_dim != aia::kHeadDim) {
        std::snprintf(buf, sizeof buf, "head_dim=%d (only %d)", p->head_dim, aia::kHeadDim);
        return buf;
    }
    if (p->heads_q / p->heads_kv > aia::kMaxGroup) {
        std::snprintf(buf, sizeof buf, "GQA group %d (at most %d query heads per key/value head)",
                      p->heads_q / p->heads_kv, aia::kMaxGroup);
        return buf;
    }
    const int64_t *strides[] = {p->q_stride, p->k_stride, p->v_stride, p->o_stride};
    for (const int64_t *s : strides)
        for (int i = 0; i < 3; ++i)
            if (s[i] % 8) return "layout: strides must be multiples of 8 elements (16-byte rows)";
    if (p->heads_q > 65535 || int64_t(p->batch) * 3 > 65535)
        return "grid: batch or heads too large";
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || device < 0 || device >= count) {
        cudaGetLastError();
        return "device: no such CUDA device";
    }
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    if (major != 8 || minor != 6) {
        std::snprintf(buf, sizeof buf, "compute capability %d.%d (built and validated for 8.6)", major, minor);
        return buf;
    }
    return "";
}

aia::Dims dims_of(const aia_problem *p) {
    aia::Dims d;
    d.batch = p->batch;
    d.hq = p->heads_q;
    d.hkv = p->heads_kv;
    d.nq = p->seq_q;
    d.nkv = p->seq_kv;
    for (int i = 0; i < 3; ++i) {
        d.qs[i] = p->q_stride[i];
        d.ks[i] = p->k_stride[i];
        d.vs[i] = p->v_stride[i];
        d.os[i] = p->o_stride[i];
    }
    const float scale = p->scale > 0.f ? p->scale : 1.0f / std::sqrt(float(p->head_dim));
    d.mul = scale * 1.4426950408889634f;
    static const float range_limit = [] {
        const char *e = std::getenv("AIA_RANGE_LIMIT");
        return e ? float(std::atof(e)) : 4096.0f;
    }();
    d.range_limit = range_limit;
    d.bf16 = p->dtype == AIA_BF16;
    d.pv_i8 = pv_i8();
    return d;
}

bool aligned16(const void *ptr) { return (reinterpret_cast<uintptr_t>(ptr) & 15) == 0; }

}  // namespace

extern "C" {

AIA_API uint32_t aia_version(void) { return (uint32_t(AIA_ABI_MAJOR) << 16) | AIA_ABI_MINOR; }

AIA_API const char *aia_unsupported_reason(int device, const aia_problem *problem) {
    g_reason = malformed(problem);
    if (g_reason.empty()) g_reason = unsupported(device, problem);
    return g_reason.c_str();
}

AIA_API aia_status aia_supports(int device, const aia_problem *problem) {
    const std::string bad = malformed(problem);
    if (!bad.empty()) return fail(AIA_INVALID_ARGUMENT, bad);
    const std::string why = unsupported(device, problem);
    return why.empty() ? AIA_OK : fail(AIA_UNSUPPORTED, why);
}

AIA_API aia_status aia_workspace_size(const aia_problem *problem, size_t *bytes) {
    const std::string bad = malformed(problem);
    if (!bad.empty()) return fail(AIA_INVALID_ARGUMENT, bad);
    if (!bytes) return fail(AIA_INVALID_ARGUMENT, "bytes is NULL");
    if (problem->head_dim != aia::kHeadDim) return fail(AIA_UNSUPPORTED, "head_dim");
    *bytes = aia::workspace_layout(dims_of(problem), nullptr, nullptr);
    return AIA_OK;
}

AIA_API aia_status aia_forward(const aia_problem *problem, const void *q, const void *k, const void *v, void *out,
                               void *workspace, size_t workspace_bytes, void *cuda_stream) {
    const std::string bad = malformed(problem);
    if (!bad.empty()) return fail(AIA_INVALID_ARGUMENT, bad);
    if (!q || !k || !v || !out || !workspace) return fail(AIA_INVALID_ARGUMENT, "NULL tensor or workspace pointer");
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return fail(AIA_CUDA_ERROR, "cudaGetDevice failed");
    }
    const std::string why = unsupported(device, problem);
    if (!why.empty()) return fail(AIA_UNSUPPORTED, why);
    if (!aligned16(q) || !aligned16(k) || !aligned16(v) || !aligned16(out) || !aligned16(workspace))
        return fail(AIA_UNSUPPORTED, "layout: tensor or workspace pointer not 16-byte aligned");
    const aia::Dims d = dims_of(problem);
    aia::Buffers w;
    const size_t need = aia::workspace_layout(d, workspace, &w);
    if (workspace_bytes < need)
        return fail(AIA_WORKSPACE_TOO_SMALL, "workspace has " + std::to_string(workspace_bytes) + " bytes, needs " +
                                                 std::to_string(need));
    const cudaError_t err = aia::launch(d, q, k, v, out, w, block_n(), static_cast<cudaStream_t>(cuda_stream));
    if (err != cudaSuccess) return fail(AIA_CUDA_ERROR, std::string("launch: ") + cudaGetErrorString(err));
    return AIA_OK;
}

AIA_API const char *aia_status_string(aia_status status) {
    switch (status) {
        case AIA_OK: return "AIA_OK";
        case AIA_UNSUPPORTED: return "AIA_UNSUPPORTED";
        case AIA_INVALID_ARGUMENT: return "AIA_INVALID_ARGUMENT";
        case AIA_WORKSPACE_TOO_SMALL: return "AIA_WORKSPACE_TOO_SMALL";
        case AIA_CUDA_ERROR: return "AIA_CUDA_ERROR";
    }
    return "unknown status";
}

AIA_API const char *aia_last_error(void) { return g_last_error.c_str(); }

AIA_API const char *aia_describe(void) {
    static const std::string text = [] {
        char buf[200];
        std::snprintf(buf, sizeof buf,
                      "ampere-int8-attention %s (ABI %d.%d, git %s, CUDA %d.%d, sm_86); PV %s, key block %d",
                      AIA_VERSION, AIA_ABI_MAJOR, AIA_ABI_MINOR, AIA_GIT, CUDART_VERSION / 1000,
                      CUDART_VERSION % 1000 / 10, pv_i8() ? "int8 (AIA_PV=i8)" : "fp16",
                      pv_i8() ? aia::kI8Block : block_n());
        return std::string(buf);
    }();
    return text.c_str();
}

}  // extern "C"
