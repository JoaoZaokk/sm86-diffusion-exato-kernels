"""Real GPU parity tests for every CUDA + Triton kernel in sm86-diffusion-exato-kernels."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "build" / "torch-cuda"))
import sm86_diffusion_exato as de  # noqa: E402


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().flatten(), b.float().flatten()
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _fwht256_ref(x: torch.Tensor) -> torch.Tensor:
    """Exact radix-4 H4 stages (S=1, 4, 16, 64) in fp32 matching quant_vet.cu."""
    M, K = x.shape
    H4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=torch.float32, device=x.device,
    ) * 0.5
    y = x.float().reshape(M, K // 256, 256)
    # S=1: [..., 64, 4]
    y = torch.einsum("ij,...kj->...ki", H4, y.reshape(M, -1, 64, 4)).reshape(M, -1, 256)
    # S=4: [..., 16, 4, 4]
    y = torch.einsum("ij,...ajb->...aib", H4, y.reshape(M, -1, 16, 4, 4)).reshape(M, -1, 256)
    # S=16: [..., 4, 4, 16]
    y = torch.einsum("ij,...ajb->...aib", H4, y.reshape(M, -1, 4, 4, 16)).reshape(M, -1, 256)
    # S=64: [..., 4, 64]
    y = torch.einsum("ij,...jb->...ib", H4, y.reshape(M, -1, 4, 64)).reshape(M, K)
    return y


def _convrot256_ref(y: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, torch.Tensor]:
    yr = _fwht256_ref(y)
    fltmax = 3.38953139e38 if out_dtype == torch.bfloat16 else 65504.0
    amax = yr.abs().amax(dim=1, keepdim=True)
    scale = torch.clamp(torch.clamp(amax, max=fltmax) * (1.0 / 127.0), min=1.0e-30)
    scale_t = scale.to(out_dtype).float()
    v = yr.to(out_dtype).float()
    q = torch.clamp(torch.round((v / scale_t).to(out_dtype).float()), -128.0, 127.0).to(torch.int8)
    return q, scale


def _situ_ref(h: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    a = (4.0 * torch.tanh(g / 4.0)) * torch.sigmoid(g)
    b = 25.0 * torch.tanh(h / 25.0)
    return a * b


def _rope_ref(y: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    # y: [B, L, H, 128] bf16, freqs: [1|B, 1, L, 64, 2, 2] fp32
    yf = y.float().reshape(*y.shape[:-1], 64, 2)
    f = freqs.transpose(1, 2)  # [1|B, L, 1, 64, 2, 2]
    o0 = f[..., 0, 0] * yf[..., 0] + f[..., 0, 1] * yf[..., 1]
    o1 = f[..., 1, 0] * yf[..., 0] + f[..., 1, 1] * yf[..., 1]
    return torch.stack([o0, o1], dim=-1).reshape_as(y).to(torch.bfloat16)


def run_all() -> dict[str, dict]:
    torch.manual_seed(42)
    results: dict[str, dict] = {}

    def check(name: str, out: torch.Tensor, ref: torch.Tensor, exact: bool = False, tol: float = 0.0):
        diff = (out.float() - ref.float()).abs()
        max_abs = float(diff.max().item())
        cos = _cos(out, ref)
        eq = bool(torch.equal(out, ref))
        ok = eq if exact else (max_abs <= tol or cos >= 0.999)
        results[name] = {"max_abs_diff": max_abs, "cos_sim": cos, "bit_exact": eq, "pass": ok}
        status = "EXACT" if eq else ("PASS" if ok else "FAIL")
        print(f"[{status:5s}] {name:30s} max_abs={max_abs:.6g} cos={cos:.8f}")
        assert ok, f"Parity failed for {name}: max_abs={max_abs}, cos={cos}"

    # 1. quant_convrot256 act=0 (bf16 + fp16)
    for dt_name, dt in [("bf16", torch.bfloat16), ("fp16", torch.float16)]:
        x = torch.randn(256, 4096, device="cuda", dtype=dt)
        q, s = de.quant_convrot256(x, act=0)
        qr, sr = _convrot256_ref(x, dt)
        check(f"quant_convrot256_act0_{dt_name}_q", q, qr, tol=1.0)
        check(f"quant_convrot256_act0_{dt_name}_s", s, sr, tol=1e-5)

    # 2. quant_convrot256 act=2 (SwiGLU single ptr)
    x2 = torch.randn(256, 4096 * 2, device="cuda", dtype=torch.bfloat16)
    g, u = x2.chunk(2, dim=-1)
    q, s = de.quant_convrot256(x2, act=2)
    qr, sr = _convrot256_ref((F.silu(g.float()) * u.float()).to(torch.bfloat16))
    check("quant_convrot256_act2_q", q, qr, tol=1.0)
    check("quant_convrot256_act2_s", s, sr, tol=1e-5)

    # 3. quant_convrot256_pair act=3 (swiglu2) & act=4 (sigmoid_gate)
    a = torch.randn(256, 4096, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(256, 4096, device="cuda", dtype=torch.bfloat16)
    q3, s3 = de.quant_convrot256_pair(a, b, act=3)
    qr3, sr3 = _convrot256_ref(F.silu(a) * b)
    check("quant_convrot256_act3_q", q3, qr3, tol=1.0)
    check("quant_convrot256_act3_s", s3, sr3, tol=1e-5)

    q4, s4 = de.quant_convrot256_pair(a, b, act=4)
    qr4, sr4 = _convrot256_ref(a * torch.sigmoid(b))
    check("quant_convrot256_act4_q", q4, qr4, tol=1.0)
    check("quant_convrot256_act4_s", s4, sr4, tol=1e-5)

    # 4. quant_convrot256_situ (act=5)
    y_situ = torch.randn(256, 4096 * 2, device="cuda", dtype=torch.bfloat16)
    hs, gs = y_situ.chunk(2, dim=-1)
    q5, s5 = de.quant_convrot256_situ(y_situ)
    qr5, sr5 = _convrot256_ref(_situ_ref(hs, gs))
    check("quant_convrot256_situ_q", q5, qr5, tol=1.0)
    check("quant_convrot256_situ_s", s5, sr5, tol=1e-5)

    # 5. rmsnorm_adaln_quant256 (Krea2/MOSS producer, M >= 1025)
    M, K, R = 1024 + 128, 3072, 1
    xp = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    scp = torch.randn(R, K, device="cuda", dtype=torch.bfloat16) * 0.1
    shp = torch.randn(R, K, device="cuda", dtype=torch.bfloat16) * 0.1
    qp, sp = de.rmsnorm_adaln_quant256(xp, scp, shp, eps=1e-6)
    yr_p = (F.rms_norm(xp.float(), (K,), eps=1e-6) * (1.0 + scp.float()) + shp.float()).to(torch.bfloat16)
    qrp, srp = _convrot256_ref(yr_p)
    check("rmsnorm_adaln_quant256_q", qp, qrp, tol=1.0)
    check("rmsnorm_adaln_quant256_s", sp, srp, tol=1e-5)

    # 6. dp_int8_gemm & dp_int8_gemm_residual
    Mg, Ng, Kg = 2048, 6144, 2048
    aq = torch.randint(-64, 64, (Mg, Kg), device="cuda", dtype=torch.int8)
    bq = torch.randint(-64, 64, (Ng, Kg), device="cuda", dtype=torch.int8)
    asc = torch.rand(Mg, device="cuda", dtype=torch.float32) * 0.05
    bsc = torch.rand(Ng, device="cuda", dtype=torch.float32) * 0.05
    out_g = de.dp_int8_gemm(aq, bq, asc, bsc)
    ref_g = ((aq.float() @ bq.float().T) * asc[:, None] * bsc[None, :]).to(torch.bfloat16)
    check("dp_int8_gemm", out_g, ref_g, tol=0.0)

    rs = torch.randn(Ng, device="cuda", dtype=torch.bfloat16) * 0.1
    res = torch.randn(Mg, Ng, device="cuda", dtype=torch.bfloat16)
    out_gr = de.dp_int8_gemm_residual(aq, bq, asc, bsc, rs, res)
    ref_gr = (res.float() + rs.float()[None, :] * ref_g.float()).to(torch.bfloat16)
    check("dp_int8_gemm_residual", out_gr, ref_gr, exact=True)

    # 7. qk_rmsrope (Krea2)
    B, L, H = 1, 512, 24
    xq = torch.randn(B, L, H * 128, device="cuda", dtype=torch.bfloat16)
    ang = torch.randn(1, 1, L, 64, device="cuda", dtype=torch.float32)
    c, sn = torch.cos(ang), torch.sin(ang)
    freqs = torch.stack([torch.stack([c, -sn], dim=-1), torch.stack([sn, c], dim=-1)], dim=-2).contiguous()
    gamma = (torch.randn(128, device="cuda", dtype=torch.float32) * 0.1 + 1.0).contiguous()
    out_qk = de.qk_rmsrope(xq, freqs, gamma, 1e-6, H, modo=11)
    y_norm = F.rms_norm(xq.view(B, L, H, 128).float(), (128,), weight=gamma, eps=1e-6).to(torch.bfloat16)
    ref_qk = _rope_ref(y_norm, freqs).view(B, L, H * 128)
    check("qk_rmsrope", out_qk, ref_qk, tol=0.01)

    # 8. qk_rmsrope_strided (FLUX.2)
    C_full = H * 128 * 3 + 4096
    x_full = torch.randn(B, L, C_full, device="cuda", dtype=torch.bfloat16)
    x_slice = x_full[:, :, H * 128:]
    out_qks = de.qk_rmsrope_strided(x_slice, freqs, gamma, 1e-6, H, modo=11)
    y_norms = F.rms_norm(x_slice[:, :, :H * 128].contiguous().view(B, L, H, 128).float(), (128,), weight=gamma, eps=1e-6).to(torch.bfloat16)
    ref_qks = _rope_ref(y_norms, freqs).view(B, L, H * 128)
    check("qk_rmsrope_strided", out_qks, ref_qks, tol=0.01)

    # 9. silu_cat (FLUX.2)
    hid, m2 = 3072, 12288
    attn_t = torch.randn(1, 512, hid, device="cuda", dtype=torch.bfloat16)
    mlp_t = torch.randn(1, 512, 2 * m2, device="cuda", dtype=torch.bfloat16)
    out_sc = de.silu_cat(attn_t, mlp_t)
    ref_sc = torch.cat([attn_t, F.silu(mlp_t[..., :m2]) * mlp_t[..., m2:]], dim=-1)
    check("silu_cat", out_sc, ref_sc, exact=True)

    # 10. pos_gate_res (Z-Image)
    xz = torch.randn(1, 512, 3840, device="cuda", dtype=torch.bfloat16)
    yz = torch.randn(1, 512, 3840, device="cuda", dtype=torch.bfloat16)
    wz = torch.randn(3840, device="cuda", dtype=torch.bfloat16)
    tgz = torch.tanh(torch.randn(1, 1, 3840, device="cuda", dtype=torch.bfloat16))
    out_pos = de.pos_gate_res(xz, yz, wz, tgz, 1e-5, sq=1)
    ref_pos = xz + tgz * F.rms_norm(yz, (3840,), weight=wz, eps=1e-5)
    check("pos_gate_res", out_pos, ref_pos, tol=0.05)

    # 11. pre_mod_quant (Z-Image)
    scz = torch.randn(1, 1, 3840, device="cuda", dtype=torch.bfloat16) * 0.1
    qpre, spre = de.pre_mod_quant(xz, wz, scz, 1e-5, sq=1)
    mpre = F.rms_norm(xz, (3840,), weight=wz, eps=1e-5) * (1.0 + scz)
    qrpre, srpre = _convrot256_ref(mpre.view(-1, 3840))
    check("pre_mod_quant_q", qpre, qrpre, tol=1.0)
    check("pre_mod_quant_s", spre, srpre, tol=1e-5)

    # 12. prod_adaln_quant (Qwen-Image 2.1, stats=0 and stats=1)
    xq21 = torch.randn(1, 512, 4096, device="cuda", dtype=torch.bfloat16)
    scq21 = torch.randn(1, 4096, device="cuda", dtype=torch.bfloat16) * 0.1
    mq21 = (F.layer_norm(xq21.float(), (4096,), eps=1e-6) * (1.0 + scq21.float())).to(torch.bfloat16).view(-1, 4096)
    qrq21, srq21 = _convrot256_ref(mq21)
    for st_mode in (0, 1):
        qq, sq_ = de.prod_adaln_quant(xq21, scq21, 1e-6, stats=st_mode)
        check(f"prod_adaln_quant_stats{st_mode}_q", qq, qrq21, tol=1.0)
        check(f"prod_adaln_quant_stats{st_mode}_s", sq_, srq21, tol=1e-5)

    # 13. Triton auto_attn_pv16 (GQA 24/6, L=1024, D=128)
    qa = torch.randn(1, 24, 1024, 128, device="cuda", dtype=torch.bfloat16)
    ka = torch.randn(1, 6, 1024, 128, device="cuda", dtype=torch.bfloat16)
    va = torch.randn(1, 6, 1024, 128, device="cuda", dtype=torch.bfloat16)
    out_ta = de.auto_attn_pv16(qa, ka, va)
    ref_ta = F.scaled_dot_product_attention(qa.float(), ka.float(), va.float(), enable_gqa=True).to(torch.bfloat16)
    check("triton_auto_attn_pv16", out_ta, ref_ta, tol=0.05)

    # 14. Triton bias_attn_pv16 (region bias, GQA 24/6, L=1024, D=128)
    txtlen, reflen, logb = 128, 256, 0.7
    out_tb = de.bias_attn_pv16(qa, ka, va, txtlen, reflen, logb)
    mask = torch.zeros((1, 1, 1024, 1024), device="cuda", dtype=torch.float32)
    mask[:, :, txtlen + reflen:, txtlen:txtlen + reflen] = logb
    ref_tb = F.scaled_dot_product_attention(qa.float(), ka.float(), va.float(), attn_mask=mask, enable_gqa=True).to(torch.bfloat16)
    check("triton_bias_attn_pv16", out_tb, ref_tb, tol=0.05)

    # 15. ampere-int8-attention (optional, sm_86)
    if de.aia_available():
        q_a = torch.randn(1, 1024, 24, 128, device="cuda", dtype=torch.bfloat16)
        k_a = torch.randn(1, 1024, 6, 128, device="cuda", dtype=torch.bfloat16)
        v_a = torch.randn(1, 1024, 6, 128, device="cuda", dtype=torch.bfloat16)
        if de.aia_supports(q_a, k_a, v_a):
            out_aia = de.aia_attention(q_a, k_a, v_a)
            ref_aia = F.scaled_dot_product_attention(
                q_a.transpose(1, 2).float(), k_a.transpose(1, 2).float(), v_a.transpose(1, 2).float(), enable_gqa=True
            ).transpose(1, 2).to(torch.bfloat16)
            check("ampere_int8_attention_bf16", out_aia, ref_aia, tol=0.1)

    print(f"\nALL {len(results)} PARITY CHECKS PASSED! peak_vram={torch.cuda.max_memory_allocated()/1024**2:.1f} MiB")
    return results


if __name__ == "__main__":
    run_all()
