"""Pure Triton exact BF16/FP16-PV FlashAttention wrappers (head_dim=128, GQA/MHA)."""
from __future__ import annotations

import math
import torch

from . import _auto_kernel
from . import _bias_kernel


def auto_attn_pv16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Exact BF16 attention with FP16 PV accumulation and per-block exponent range guard (c3e).
    q: (B, H, Lq, 128), k/v: (B, Hk, Lk, 128) bf16 views. Returns (B, H, Lq, 128) bf16.
    """
    assert q.is_cuda and q.dtype == torch.bfloat16 and q.shape[-1] == 128
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    return _auto_kernel.run(q, k, v, out, scale)


def bias_attn_pv16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    txtlen: int,
    reflen: int,
    logb: float,
) -> torch.Tensor:
    """Exact BF16 region-bias attention (edit/reference boost log(b) on target rows x ref cols).
    q: (1, H, L, 128), k/v: (1, Hk, L, 128) bf16 views. Returns (1, H, L, 128) bf16.
    """
    assert q.is_cuda and q.dtype == torch.bfloat16 and q.shape[0] == 1 and q.shape[-1] == 128
    return _bias_kernel._triton_bias(q, k, v, int(txtlen), int(reflen), float(logb))
