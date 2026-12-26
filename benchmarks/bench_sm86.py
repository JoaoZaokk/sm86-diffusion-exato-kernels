"""Lightweight GPU micro-benchmark + parity summary -> benchmarks/bench_sm86.json."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "build" / "torch-cuda"))
sys.path.insert(0, str(ROOT / "tests"))
import sm86_diffusion_exato as de  # noqa: E402
import test_parity_all as tp  # noqa: E402


def bench_us(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) * 1000.0 / iters


def main() -> None:
    parity = tp.run_all()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(0)

    benches: list[dict] = []

    def add(name: str, shape: str, fused_fn, ref_fn, iters: int = 50):
        t_ref = bench_us(ref_fn, warmup=10, iters=iters)
        t_fus = bench_us(fused_fn, warmup=10, iters=iters)
        spd = t_ref / t_fus if t_fus > 0 else 0.0
        row = {
            "kernel": name,
            "shape": shape,
            "fused_us": round(t_fus, 2),
            "pytorch_ref_us": round(t_ref, 2),
            "speedup": round(spd, 2),
        }
        benches.append(row)
        print(f"BENCH {name:28s} {shape:22s} fused={t_fus:8.2f} us  ref={t_ref:8.2f} us  speedup={spd:5.2f}x")

    # quant_convrot256 act=0
    x = torch.randn(4096, 3072, device="cuda", dtype=torch.bfloat16)
    add("quant_convrot256_act0", "4096x3072 bf16",
        lambda: de.quant_convrot256(x, act=0),
        lambda: tp._convrot256_ref(x, torch.bfloat16), iters=30)

    # quant_convrot256_pair act=3 (swiglu2) & act=4 (sigmoid_gate)
    a = torch.randn(4096, 3072, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(4096, 3072, device="cuda", dtype=torch.bfloat16)
    add("quant_convrot256_swiglu2", "4096x3072 bf16",
        lambda: de.quant_convrot256_pair(a, b, act=3),
        lambda: tp._convrot256_ref(F.silu(a) * b), iters=30)
    add("quant_convrot256_siggate", "4096x3072 bf16",
        lambda: de.quant_convrot256_pair(a, b, act=4),
        lambda: tp._convrot256_ref(a * torch.sigmoid(b)), iters=30)

    # rmsnorm_adaln_quant256 (Krea2/MOSS)
    sc = torch.randn(1, 3072, device="cuda", dtype=torch.bfloat16) * 0.1
    sh = torch.randn(1, 3072, device="cuda", dtype=torch.bfloat16) * 0.1
    add("rmsnorm_adaln_quant256", "4096x3072 bf16",
        lambda: de.rmsnorm_adaln_quant256(x, sc, sh, eps=1e-6),
        lambda: tp._convrot256_ref((F.rms_norm(x.float(), (3072,), eps=1e-6) * (1.0 + sc.float()) + sh.float()).to(torch.bfloat16)), iters=30)

    # dp_int8_gemm (vs dequantized fp32->bf16 matmul reference)
    aq = torch.randint(-64, 64, (2048, 2048), device="cuda", dtype=torch.int8)
    bq = torch.randint(-64, 64, (6144, 2048), device="cuda", dtype=torch.int8)
    asc = torch.rand(2048, device="cuda", dtype=torch.float32) * 0.05
    bsc = torch.rand(6144, device="cuda", dtype=torch.float32) * 0.05
    add("dp_int8_gemm", "2048x6144x2048 int8",
        lambda: de.dp_int8_gemm(aq, bq, asc, bsc),
        lambda: ((aq.to(torch.bfloat16) @ bq.to(torch.bfloat16).T) * asc[:, None].to(torch.bfloat16) * bsc[None, :].to(torch.bfloat16)), iters=30)

    # dp_int8_gemm_residual
    rs = torch.randn(6144, device="cuda", dtype=torch.bfloat16) * 0.1
    res = torch.randn(2048, 6144, device="cuda", dtype=torch.bfloat16)
    add("dp_int8_gemm_residual", "2048x6144x2048 int8",
        lambda: de.dp_int8_gemm_residual(aq, bq, asc, bsc, rs, res),
        lambda: res + rs * ((aq.to(torch.bfloat16) @ bq.to(torch.bfloat16).T) * asc[:, None].to(torch.bfloat16) * bsc[None, :].to(torch.bfloat16)), iters=30)

    # qk_rmsrope (Krea2)
    xq = torch.randn(1, 2048, 24 * 128, device="cuda", dtype=torch.bfloat16)
    ang = torch.randn(1, 1, 2048, 64, device="cuda", dtype=torch.float32)
    c, sn = torch.cos(ang), torch.sin(ang)
    freqs = torch.stack([torch.stack([c, -sn], dim=-1), torch.stack([sn, c], dim=-1)], dim=-2).contiguous()
    gamma = (torch.randn(128, device="cuda", dtype=torch.float32) * 0.1 + 1.0).contiguous()
    add("qk_rmsrope", "1x2048x24x128 bf16",
        lambda: de.qk_rmsrope(xq, freqs, gamma, 1e-6, 24, modo=11),
        lambda: tp._rope_ref(F.rms_norm(xq.view(1, 2048, 24, 128).float(), (128,), weight=gamma, eps=1e-6).to(torch.bfloat16), freqs).view(1, 2048, 24 * 128), iters=50)

    # silu_cat (FLUX.2)
    attn_t = torch.randn(1, 1024, 3072, device="cuda", dtype=torch.bfloat16)
    mlp_t = torch.randn(1, 1024, 2 * 12288, device="cuda", dtype=torch.bfloat16)
    add("silu_cat", "1x1024 (3072+12288)",
        lambda: de.silu_cat(attn_t, mlp_t),
        lambda: torch.cat([attn_t, F.silu(mlp_t[..., :12288]) * mlp_t[..., 12288:]], dim=-1), iters=50)

    # pos_gate_res (Z-Image)
    xz = torch.randn(1, 1024, 3840, device="cuda", dtype=torch.bfloat16)
    yz = torch.randn(1, 1024, 3840, device="cuda", dtype=torch.bfloat16)
    wz = torch.randn(3840, device="cuda", dtype=torch.bfloat16)
    tgz = torch.tanh(torch.randn(1, 1, 3840, device="cuda", dtype=torch.bfloat16))
    add("pos_gate_res", "1x1024x3840 bf16",
        lambda: de.pos_gate_res(xz, yz, wz, tgz, 1e-5, sq=1),
        lambda: xz + tgz * F.rms_norm(yz, (3840,), weight=wz, eps=1e-5), iters=50)

    # pre_mod_quant (Z-Image)
    scz = torch.randn(1, 1, 3840, device="cuda", dtype=torch.bfloat16) * 0.1
    add("pre_mod_quant", "1x1024x3840 bf16",
        lambda: de.pre_mod_quant(xz, wz, scz, 1e-5, sq=1),
        lambda: tp._convrot256_ref((F.rms_norm(xz, (3840,), weight=wz, eps=1e-5) * (1.0 + scz)).view(-1, 3840)), iters=30)

    # prod_adaln_quant (Qwen-Image 2.1)
    xq21 = torch.randn(1, 1024, 4096, device="cuda", dtype=torch.bfloat16)
    scq21 = torch.randn(1, 4096, device="cuda", dtype=torch.bfloat16) * 0.1
    add("prod_adaln_quant_stats0", "1x1024x4096 bf16",
        lambda: de.prod_adaln_quant(xq21, scq21, 1e-6, stats=0),
        lambda: tp._convrot256_ref((F.layer_norm(xq21.float(), (4096,), eps=1e-6) * (1.0 + scq21.float())).to(torch.bfloat16).view(-1, 4096)), iters=30)

    # Triton auto_attn_pv16 (vs PyTorch SDPA bf16)
    qa = torch.randn(1, 24, 2048, 128, device="cuda", dtype=torch.bfloat16)
    ka = torch.randn(1, 6, 2048, 128, device="cuda", dtype=torch.bfloat16)
    va = torch.randn(1, 6, 2048, 128, device="cuda", dtype=torch.bfloat16)
    add("triton_auto_attn_pv16", "1x24/6x2048x128 bf16",
        lambda: de.auto_attn_pv16(qa, ka, va),
        lambda: F.scaled_dot_product_attention(qa, ka, va, enable_gqa=True), iters=30)

    # Triton bias_attn_pv16 (vs PyTorch SDPA bf16 with dense mask)
    mask = torch.zeros((1, 1, 2048, 2048), device="cuda", dtype=torch.bfloat16)
    mask[:, :, 384:, 128:384] = 0.7
    add("triton_bias_attn_pv16", "1x24/6x2048x128 bias",
        lambda: de.bias_attn_pv16(qa, ka, va, 128, 256, 0.7),
        lambda: F.scaled_dot_product_attention(qa, ka, va, attn_mask=mask, enable_gqa=True), iters=30)

    # ampere-int8-attention (vs PyTorch SDPA bf16)
    if de.aia_available():
        q_a = torch.randn(1, 2048, 24, 128, device="cuda", dtype=torch.bfloat16)
        k_a = torch.randn(1, 2048, 6, 128, device="cuda", dtype=torch.bfloat16)
        v_a = torch.randn(1, 2048, 6, 128, device="cuda", dtype=torch.bfloat16)
        if de.aia_supports(q_a, k_a, v_a):
            add("ampere_int8_attention", "1x2048x24/6x128 bf16",
                lambda: de.aia_attention(q_a, k_a, v_a),
                lambda: F.scaled_dot_product_attention(q_a.transpose(1, 2), k_a.transpose(1, 2), v_a.transpose(1, 2), enable_gqa=True).transpose(1, 2), iters=30)

    payload = {
        "device": torch.cuda.get_device_name(0),
        "compute_cap": ".".join(map(str, torch.cuda.get_device_capability(0))),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": __import__("triton").__version__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
        "parity": parity,
        "microbenchmarks": benches,
    }
    out_path = ROOT / "benchmarks" / "bench_sm86.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {out_path} (peak_vram={payload['peak_vram_mib']} MiB)")


if __name__ == "__main__":
    main()
