"""PyTorch wrappers for sm86-diffusion-exato CUDA C ABI kernels and optional ampere-int8-attention."""
from __future__ import annotations

import ctypes
import torch

from ._loader import AiaProblem, get_aia, get_lib


def _stream(t: torch.Tensor) -> int:
    return torch.cuda.current_stream(t.device).cuda_stream


def _dtype_code(dt: torch.dtype) -> int:
    if dt == torch.float16:
        return 0
    if dt == torch.bfloat16:
        return 1
    raise ValueError(f"Unsupported dtype {dt}; expected float16 or bfloat16")


def api_version() -> tuple[int, int]:
    v = int(get_lib().de_api_version())
    return (v >> 16, v & 0xFFFF)


def quant_convrot256(
    x: torch.Tensor,
    act: int = 0,
    stoch: bool = False,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rowwise ConvRot-256 FWHT + INT8 quantization.
    x: (M, K) for act=0, or (M, 2K) for act=2 (SwiGLU) / act=5 (situ, bf16 only).
    Returns (q int8 [M, K], scales fp32 [M, 1]).
    """
    assert x.is_cuda and x.dim() == 2 and x.is_contiguous()
    dt = _dtype_code(x.dtype)
    M, cols = x.shape
    K = cols // 2 if act in (2, 5) else cols
    q = torch.empty((M, K), dtype=torch.int8, device=x.device)
    s = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    with torch.cuda.device(x.device):
        rc = get_lib().de_quant_convrot256(
            x.data_ptr(), q.data_ptr(), s.data_ptr(),
            M, K, dt, int(act), 1 if stoch else 0, int(seed), _stream(x),
        )
    if rc != 0:
        raise RuntimeError(f"de_quant_convrot256 failed with rc={rc}")
    return q, s


def quant_convrot256_pair(
    a: torch.Tensor,
    b: torch.Tensor,
    act: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-pointer fused activation + ConvRot-256 INT8 quantization (bf16).
    act=3: swiglu2 (silu(a)*b); act=4: sigmoid_gate (a*sigmoid(b)).
    """
    assert a.is_cuda and b.is_cuda and a.device == b.device
    assert a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
    assert a.dim() == 2 and a.shape == b.shape and a.is_contiguous() and b.is_contiguous()
    M, K = a.shape
    q = torch.empty((M, K), dtype=torch.int8, device=a.device)
    s = torch.empty((M, 1), dtype=torch.float32, device=a.device)
    with torch.cuda.device(a.device):
        rc = get_lib().de_quant_convrot256_pair(
            a.data_ptr(), b.data_ptr(), q.data_ptr(), s.data_ptr(),
            M, K, int(act), _stream(a),
        )
    if rc != 0:
        raise RuntimeError(f"de_quant_convrot256_pair failed with rc={rc}")
    return q, s


def quant_convrot256_situ(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused situ(*y.chunk(2, -1)) + ConvRot-256 INT8 quantization (bf16 [M, 2K])."""
    return quant_convrot256(y, act=5, stoch=False, seed=0)


def rmsnorm_adaln_quant256(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused RMSNorm + adaLN(scale, shift) + ConvRot-256 FWHT + INT8 producer (Krea2/MOSS).
    x: (M, K) bf16/fp16; scale, shift: (R, K) same dtype with M % R == 0.
    """
    assert x.is_cuda and x.dim() == 2 and x.is_contiguous()
    assert scale.is_contiguous() and shift.is_contiguous() and scale.shape == shift.shape
    dt = _dtype_code(x.dtype)
    M, K = x.shape
    R = scale.shape[0]
    q = torch.empty((M, K), dtype=torch.int8, device=x.device)
    s = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    with torch.cuda.device(x.device):
        rc = get_lib().de_rmsnorm_adaln_quant256(
            x.data_ptr(), scale.data_ptr(), shift.data_ptr(), q.data_ptr(), s.data_ptr(),
            M, K, R, float(eps), dt, _stream(x),
        )
    if rc != 0:
        raise RuntimeError(f"de_rmsnorm_adaln_quant256 failed with rc={rc}")
    return q, s


def dp_int8_gemm(
    a_q: torch.Tensor,
    b_q: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
) -> torch.Tensor:
    """CUTLASS Sm80 data-parallel INT8 GEMM: bf16((a_q @ b_q.T) * a_scale[:,None] * b_scale[None,:])."""
    assert a_q.is_cuda and b_q.is_cuda and a_q.dtype == torch.int8 and b_q.dtype == torch.int8
    assert a_q.is_contiguous() and b_q.is_contiguous()
    M, K = a_q.shape
    N, Kb = b_q.shape
    assert K == Kb
    out = torch.empty((M, N), dtype=torch.bfloat16, device=a_q.device)
    with torch.cuda.device(a_q.device):
        rc = get_lib().dp_128x256x64_s3_sw8(
            a_q.data_ptr(), b_q.data_ptr(), a_scale.data_ptr(), b_scale.data_ptr(), out.data_ptr(),
            M, N, K, _stream(a_q),
        )
    if rc != 0:
        raise RuntimeError(f"dp_128x256x64_s3_sw8 failed with rc={rc}")
    return out


def dp_int8_gemm_residual(
    a_q: torch.Tensor,
    b_q: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    res_scale: torch.Tensor,
    residual: torch.Tensor,
) -> torch.Tensor:
    """CUTLASS Sm80 data-parallel INT8 GEMM with fused residual epilogue:
    bf16(residual + res_scale * bf16((a_q @ b_q.T) * a_scale * b_scale)).
    """
    assert a_q.is_cuda and b_q.is_cuda and a_q.dtype == torch.int8 and b_q.dtype == torch.int8
    assert residual.dtype == torch.bfloat16 and res_scale.dtype == torch.bfloat16
    assert a_q.is_contiguous() and b_q.is_contiguous() and residual.is_contiguous() and res_scale.is_contiguous()
    M, K = a_q.shape
    N, Kb = b_q.shape
    assert K == Kb
    out = torch.empty((M, N), dtype=torch.bfloat16, device=a_q.device)
    with torch.cuda.device(a_q.device):
        rc = get_lib().dpr_128x256x64_s3_sw16(
            a_q.data_ptr(), b_q.data_ptr(), a_scale.data_ptr(), b_scale.data_ptr(),
            res_scale.data_ptr(), residual.data_ptr(), out.data_ptr(),
            M, N, K, _stream(a_q),
        )
    if rc != 0:
        raise RuntimeError(f"dpr_128x256x64_s3_sw16 failed with rc={rc}")
    return out


def qk_rmsrope(
    x: torch.Tensor,
    freqs: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    heads: int,
    modo: int = 11,
) -> torch.Tensor:
    """Fused QK-RMSNorm + RoPE for head_dim=128 bf16 [B, L, H*128]."""
    assert x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous() and x.dim() == 3
    assert freqs.dtype == torch.float32 and freqs.is_contiguous()
    assert gamma.dtype == torch.float32 and gamma.is_contiguous() and gamma.numel() == 128
    B, L, _ = x.shape
    fbatch = 1 if freqs.shape[0] > 1 else 0
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        rc = get_lib().de_qk_rmsrope(
            x.data_ptr(), freqs.data_ptr(), gamma.data_ptr(), out.data_ptr(),
            B, L, int(heads), fbatch, float(eps), int(modo), _stream(x),
        )
    if rc != 0:
        raise RuntimeError(f"de_qk_rmsrope failed with rc={rc}")
    return out


def qk_rmsrope_strided(
    x: torch.Tensor,
    freqs: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    heads: int,
    modo: int = 11,
) -> torch.Tensor:
    """Strided fused QK-RMSNorm + RoPE for head_dim=128 bf16 [B, L, C] with tok_stride >= H*128."""
    assert x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 3 and x.stride(2) == 1
    assert freqs.dtype == torch.float32 and freqs.is_contiguous()
    assert gamma.dtype == torch.float32 and gamma.is_contiguous() and gamma.numel() == 128
    B, L, _ = x.shape
    fbatch = 1 if freqs.shape[0] > 1 else 0
    out = torch.empty((B, L, int(heads) * 128), dtype=torch.bfloat16, device=x.device)
    with torch.cuda.device(x.device):
        rc = get_lib().de_qk_rmsrope_strided(
            x.data_ptr(), freqs.data_ptr(), gamma.data_ptr(), out.data_ptr(),
            B, L, int(heads), x.stride(1), fbatch, float(eps), int(modo), _stream(x),
        )
    if rc != 0:
        raise RuntimeError(f"de_qk_rmsrope_strided failed with rc={rc}")
    return out


def silu_cat(attn: torch.Tensor, mlp: torch.Tensor) -> torch.Tensor:
    """Fused silu(mlp[..., :m2]) * mlp[..., m2:] written directly into cat([attn, mlp_out], -1)."""
    assert attn.is_cuda and mlp.is_cuda and attn.dtype == torch.bfloat16 and mlp.dtype == torch.bfloat16
    assert attn.dim() == 3 and mlp.dim() == 3 and attn.stride(2) == 1 and mlp.stride(2) == 1
    B, L, hid = attn.shape
    m2 = mlp.shape[2] // 2
    out = torch.empty((B, L, hid + m2), dtype=torch.bfloat16, device=attn.device)
    with torch.cuda.device(attn.device):
        rc = get_lib().de_silu_cat(
            attn.data_ptr(), attn.stride(1), mlp.data_ptr(), mlp.stride(1), out.data_ptr(),
            B, L, int(hid), int(m2), _stream(attn),
        )
    if rc != 0:
        raise RuntimeError(f"de_silu_cat failed with rc={rc}")
    return out


def pos_gate_res(
    x: torch.Tensor,
    y: torch.Tensor,
    w: torch.Tensor,
    tg: torch.Tensor,
    eps: float,
    sq: int = 1,
) -> torch.Tensor:
    """Z-Image fused RMSNorm(3840) + tg * norm(y) + x residual (bf16 [B, L, 3840])."""
    assert x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 3 and x.shape[2] == 3840
    assert x.is_contiguous() and y.is_contiguous() and w.is_contiguous() and tg.is_contiguous()
    B, L, _ = x.shape
    tg_per_batch = 1 if tg.shape[0] > 1 else 0
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        rc = get_lib().de_pos_gate_res(
            x.data_ptr(), y.data_ptr(), w.data_ptr(), tg.data_ptr(), out.data_ptr(),
            B, L, tg_per_batch, float(eps), int(sq), _stream(x),
        )
    if rc != 0:
        raise RuntimeError(f"de_pos_gate_res failed with rc={rc}")
    return out


def pre_mod_quant(
    x: torch.Tensor,
    w: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    sq: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Z-Image fused RMSNorm(3840) + (1 + scale) + ConvRot-256 + INT8 (bf16 [B, L, 3840])."""
    assert x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 3 and x.shape[2] == 3840
    assert x.is_contiguous() and w.is_contiguous() and scale.is_contiguous()
    B, L, _ = x.shape
    sc_per_batch = 1 if scale.shape[0] > 1 else 0
    q = torch.empty((B * L, 3840), dtype=torch.int8, device=x.device)
    s = torch.empty((B * L, 1), dtype=torch.float32, device=x.device)
    with torch.cuda.device(x.device):
        rc = get_lib().de_pre_mod_quant(
            x.data_ptr(), w.data_ptr(), scale.data_ptr(), q.data_ptr(), s.data_ptr(),
            B, L, sc_per_batch, float(eps), int(sq), _stream(x),
        )
    if rc != 0:
        raise RuntimeError(f"de_pre_mod_quant failed with rc={rc}")
    return q, s


def prod_adaln_quant(
    x: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    n0: int = 0,
    cnt: int = -1,
    stats: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Qwen-Image 2.1 fused LayerNorm(4096) + (1 + scale) + ConvRot-256 + INT8 (bf16 [B, N, 4096] or [N, 4096])."""
    assert x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[-1] == 4096
    assert scale.is_contiguous() and scale.dim() == 2 and scale.shape[1] == 4096
    if x.dim() == 2:
        B, N = 1, x.shape[0]
    elif x.dim() == 3:
        B, N = x.shape[0], x.shape[1]
    else:
        raise ValueError("x must be 2D or 3D")
    R = scale.shape[0]
    q = torch.empty((B * N, 4096), dtype=torch.int8, device=x.device)
    s = torch.empty((B * N, 1), dtype=torch.float32, device=x.device)
    with torch.cuda.device(x.device):
        rc = get_lib().de_prod_adaln_quant(
            x.data_ptr(), scale.data_ptr(), q.data_ptr(), s.data_ptr(),
            B, N, R, int(n0), int(cnt), float(eps), int(stats), _stream(x),
        )
    if rc != 0:
        raise RuntimeError(f"de_prod_adaln_quant failed with rc={rc}")
    return q, s


def _make_aia_problem(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, scale: float | None) -> AiaProblem:
    B, Nq, Hq, D = q.shape
    _, Nkv, Hkv, _ = k.shape
    p = AiaProblem()
    p.struct_size = ctypes.sizeof(AiaProblem)
    p.dtype = _dtype_code(q.dtype)
    p.batch, p.heads_q, p.heads_kv = B, Hq, Hkv
    p.seq_q, p.seq_kv, p.head_dim = Nq, Nkv, D
    for i in range(3):
        p.q_stride[i] = q.stride(i)
        p.k_stride[i] = k.stride(i)
        p.v_stride[i] = v.stride(i)
        p.o_stride[i] = o.stride(i)
    p.scale = 0.0 if scale is None else float(scale)
    p.has_mask = 0
    return p


def aia_available() -> bool:
    return get_aia() is not None


def aia_describe() -> str:
    lib = get_aia()
    if lib is None:
        return "ampere-int8-attention unavailable"
    return lib.aia_describe().decode("utf-8")


def aia_supports(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float | None = None) -> bool:
    lib = get_aia()
    if lib is None or not q.is_cuda or q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        return False
    o = q
    p = _make_aia_problem(q, k, v, o, scale)
    dev = q.device.index or 0
    return lib.aia_supports(dev, ctypes.byref(p)) == 0


def aia_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float | None = None) -> torch.Tensor:
    """Ampere INT8 QK / FP16 PV attention (MIT, sm_86 validated). Layout: [B, N, H, 128] fp16/bf16."""
    lib = get_aia()
    if lib is None:
        raise RuntimeError("libampere_int8_attention.so is not available")
    o = torch.empty_like(q, memory_format=torch.contiguous_format)
    p = _make_aia_problem(q, k, v, o, scale)
    dev = q.device.index or 0
    if lib.aia_supports(dev, ctypes.byref(p)) != 0:
        reason = lib.aia_unsupported_reason(dev, ctypes.byref(p)).decode("utf-8")
        raise RuntimeError(f"aia unsupported: {reason}")
    ws_bytes = ctypes.c_size_t(0)
    rc = lib.aia_workspace_size(ctypes.byref(p), ctypes.byref(ws_bytes))
    if rc != 0:
        raise RuntimeError(f"aia_workspace_size failed: {lib.aia_last_error().decode('utf-8')}")
    ws = torch.empty(max(ws_bytes.value, 1), dtype=torch.uint8, device=q.device)
    with torch.cuda.device(q.device):
        rc = lib.aia_forward(
            ctypes.byref(p), q.data_ptr(), k.data_ptr(), v.data_ptr(), o.data_ptr(),
            ws.data_ptr(), ws_bytes.value, _stream(q),
        )
    if rc != 0:
        raise RuntimeError(f"aia_forward failed: {lib.aia_last_error().decode('utf-8')}")
    return o
