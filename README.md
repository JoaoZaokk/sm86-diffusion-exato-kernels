---
library_name: kernels
license: apache-2.0
tags:
  - fused-kernels
  - pytorch
  - cuda
  - triton
  - kernels
  - sm86
  - ampere
  - diffusion
  - int8
  - bf16
  - attention
---

# sm86-diffusion-exato-kernels

Bit-exact CUDA C ABI and Triton fusion kernels tuned for **NVIDIA Ampere (`sm_86`, RTX 3090)** diffusion models, packaged in **Hugging Face Kernels Hub (`build/torch-cuda/`)** `noarch` format with **zero `libtorch` ABI dependency** (pure C ABI loaded via `ctypes` + pure Triton Python).

All CUDA kernels are compiled into a multi-arch fatbin (`sm_80, sm_86, sm_89, sm_90, sm_120`) with per-file math flags preserved (`--use_fast_math` where required for exact ConvRot-256 / adaLN parity; IEEE non-fast-math and explicit PTX rounding for norm/RoPE/SiLU kernels). The optional `libampere_int8_attention.so` (MIT License) is compiled for `sm_86`.

## Included Kernels

| Symbol | Source | Target Archs | Notes |
|---|---|---|---|
| `quant_convrot256` | `csrc/quant_vet.cu` | `sm_80..sm_120` | ConvRot-256 FWHT-256 + INT8 rowwise quantizer (`act=0` identity, `act=2` SwiGLU, `bf16`/`fp16`, optional stochastic PCG) |
| `quant_convrot256_pair` | `csrc/quant_vet.cu` | `sm_80..sm_120` | Two-pointer fused `act=3` (`swiglu2`) and `act=4` (`sigmoid_gate`) + ConvRot-256 INT8 (`bf16`) |
| `quant_convrot256_situ` | `csrc/quant_vet.cu` | `sm_80..sm_120` | Fused `situ(hidden, gate)` + ConvRot-256 INT8 (`bf16`) |
| `rmsnorm_adaln_quant256` | `csrc/produtor.cu` | `sm_80..sm_120` | Fused RMSNorm + adaLN + ConvRot-256 + INT8 producer (`PR_WT=1`, Krea2/MOSS) |
| `dp_int8_gemm` | `csrc/dp_gemm.cu` | `sm_80..sm_120` | CUTLASS Sm80 data-parallel INT8 GEMM (`128x256x64`, 3-stage, `Identity<8>`) |
| `dp_int8_gemm_residual` | `csrc/dp_gemm.cu` | `sm_80..sm_120` | CUTLASS Sm80 data-parallel INT8 GEMM with fused residual epilogue (`Identity<16>`) |
| `qk_rmsrope` | `csrc/qk_rmsrope.cu` | `sm_80..sm_120` | Fused QK-RMSNorm + RoPE (`head_dim=128`, `bf16`, Krea2) |
| `qk_rmsrope_strided` | `csrc/qk_rmsrope_flux.cu` | `sm_80..sm_120` | Strided fused QK-RMSNorm + RoPE (`head_dim=128`, `bf16`, FLUX.2) |
| `silu_cat` | `csrc/silu_cat.cu` | `sm_80..sm_120` | Fused `silu(mlp[:m2]) * mlp[m2:]` written directly into `cat([attn, mlp_out], -1)` (`B*L <= 65535`, FLUX.2) |
| `pos_gate_res` | `csrc/pos_gate_res.cu` | `sm_80..sm_120` | Z-Image fused `x + tg * rms_norm(y, 3840)` (explicit PTX rounding) |
| `pre_mod_quant` | `csrc/pre_mod_quant.cu` | `sm_80..sm_120` | Z-Image fused `rms_norm(x, 3840) * (1 + scale)` + ConvRot-256 + INT8 |
| `prod_adaln_quant` | `csrc/prod_adaln_quant.cu` | `sm_80..sm_120` | Qwen-Image 2.1 fused `layer_norm(x, 4096) * (1 + scale)` + ConvRot-256 + INT8 (`stats=0/1`) |
| `auto_attn_pv16` | `triton/auto_kernel.py` | Triton (`sm_86` tuned) | Exact BF16 attention with FP16 `P·V` accumulation + per-block `V` exponent range guard (`c3e`) |
| `bias_attn_pv16` | `triton/bias_kernel.py` | Triton (`sm_86` tuned) | Exact BF16 region-bias attention (target rows x reference columns, no dense `L×L` mask) |
| `aia_attention` | `csrc/ampere_int8_attention/` | `sm_86` | Optional MIT-licensed INT8 QK / FP16 PV attention (runtime rejects non-8.6 with `AIA_UNSUPPORTED`) |

Note: `krea2_gate_sigmoid` was excluded because its source directory contained only problem/test scaffolding with no optimized kernel implementation.

## Parity & Micro-Benchmarks (`[MEDIDO]`, RTX 3090 `sm_86`, PyTorch `2.15.0+cu132`, Triton `3.9.0`)

Measured via `benchmarks/bench_sm86.py` (data saved in `benchmarks/bench_sm86.json`, peak VRAM `466.3 MiB` parity / `288.06 MiB` bench). All 29 parity checks pass against pure PyTorch references:

| Kernel | Shape | Fused (`us`) | PyTorch Ref (`us`) | Speedup | Parity |
|---|---|---:|---:|---:|---|
| `quant_convrot256_act0` | `4096x3072 bf16` | 69.60 | 4171.84 | 59.94x | `q`: exact (`0`), `s`: `1.86e-9` |
| `quant_convrot256_swiglu2` | `4096x3072 bf16` | 107.08 | 3269.67 | 30.54x | `q`: exact (`0`), `s`: `1.86e-9` |
| `quant_convrot256_siggate` | `4096x3072 bf16` | 107.32 | 3245.19 | 30.24x | `q`: exact (`0`), `s`: `1.86e-9` |
| `rmsnorm_adaln_quant256` | `4096x3072 bf16` | 91.65 | 3776.07 | 41.20x | `q`: `max_abs=1`, `cos=0.99999994` |
| `dp_int8_gemm` | `2048x6144x2048 int8` | 260.85 | 612.97 | 2.35x | exact (`0`) |
| `dp_int8_gemm_residual` | `2048x6144x2048 int8` | 302.73 | 956.52 | 3.16x | exact (`0`) |
| `qk_rmsrope` | `1x2048x24x128 bf16` | 37.89 | 700.33 | 18.48x | `max_abs=0.00391` (1 bf16 ULP), `cos=1.0` |
| `silu_cat` | `1x1024 (3072+12288)` | 110.59 | 252.25 | 2.28x | exact (`0`) |
| `pos_gate_res` | `1x1024x3840 bf16` | 32.22 | 85.32 | 2.65x | exact (`0`) |
| `pre_mod_quant` | `1x1024x3840 bf16` | 37.99 | 1039.36 | 27.36x | `q`: exact (`0`), `s`: `3.73e-9` |
| `prod_adaln_quant_stats0` | `1x1024x4096 bf16` | 32.70 | 1220.74 | 37.33x | `q`: `max_abs=2`, `cos=1.0` |
| `triton_auto_attn_pv16` | `1x24/6x2048x128 bf16` | 573.75 | 472.78 (SDPA) | 0.82x | `max_abs=0.00195`, `cos=0.99999928` |
| `triton_bias_attn_pv16` | `1x24/6x2048x128 bias` | 516.85 | 1391.38 (SDPA mask) | 2.69x | `max_abs=0.00195`, `cos=0.99999940` |
| `ampere_int8_attention` | `1x2048x24/6x128 bf16` | 589.41 | 575.28 (SDPA) | 0.98x | `max_abs=0.00781`, `cos=0.99995440` |

*Notes:*
- `quant_convrot256_act0_fp16` (`q`: exact `0`, `s`: `3.73e-9`), `quant_convrot256_situ` (`q`: exact `0`, `s`: `1.86e-9`), `qk_rmsrope_strided` (`max_abs=0.00781`, `cos=1.0`), and `prod_adaln_quant_stats1` (`q`: `max_abs=1`, `cos=0.99999994`) also passed in `tests/test_parity_all.py`.
- `triton_auto_attn_pv16` and `ampere_int8_attention` micro-benchmarks above are synthetic `L=2048` against PyTorch 2.15 SDPA; they target larger diffusion sequence lengths (`L=4121..8784`).

## Historical End-to-End Diffusion Model Speedups (RTX 3090 `sm_86`)

Recorded separately in ComfyUI end-to-end runs on PyTorch `2.13.0+cu130` (bit-identical to baseline):

| Model | Baseline -> Fused | Delta |
|---|---|---:|
| Krea2 INT8 ConvRot (1024²) | 7.41 -> 6.53 s/img | -11.9% |
| MOSS-Image INT8 ConvRot (25 steps) | 20.1 -> 17.0 s | -15.7% |
| FLUX.2 klein 9B bf16 (4 steps) | 3.48 -> 3.34 s | -3.3% to -4.2% |
| Z-Image turbo INT8 ConvRot (8 steps) | 3.61 -> 3.22 s | -10.1% to -11.3% |
| Qwen-Image 2.1 INT8 ConvRot (25 steps) | 11.33 -> ~10.59 s | -4.9% to -7.0% |
| `bias_attn_pv16` (Krea2 edit, real QKV vs cuDNN dense mask) | 32.4 -> 22.3 ms/call | -31% |
| `auto_attn_pv16` (t2i real QKV vs FA2 2.8.3) | per-call | -20% to -22% |

## Usage

```python
from kernels import get_kernel, get_local_kernel
import torch

# From Hub (once repository creation is enabled)
k = get_kernel("JoaoZaokk/sm86-diffusion-exato-kernels")

# Or from a local checkout
# k = get_local_kernel("/path/to/sm86-diffusion-exato-kernels")

x = torch.randn(1024, 3840, device="cuda", dtype=torch.bfloat16)
q, s = k.quant_convrot256(x, act=0)
```

## License

- Repository & `libdiffusion_exato_sm86.so`: **Apache-2.0** (`LICENSE`).
- `csrc/ampere_int8_attention/` & `libampere_int8_attention.so`: **MIT** (`csrc/ampere_int8_attention/LICENSE`, see `THIRD_PARTY_NOTICES.md`).

## Mirrors & Installation

- **GitHub (source + prebuilt `.so` Release `v1.0.0`):** https://github.com/JoaoZaokk/sm86-diffusion-exato-kernels
- **Hugging Face (`library_name: kernels`):** https://huggingface.co/JoaoZaokk/sm86-diffusion-exato-kernels

```python
from pathlib import Path
from huggingface_hub import snapshot_download
from kernels import get_local_kernel

local_dir = snapshot_download("JoaoZaokk/sm86-diffusion-exato-kernels", revision="v1")
k = get_local_kernel(Path(local_dir))
```

> Note: published as a public `model` repository with `library_name: kernels` and `tags: [kernels]` because `repo_type="kernel"` repository creation is currently restricted on this HF account.
