"""23/10: the region-bias kernel that goes into comfyui-krea2edit/split_attn.py (bias log(b) on target rows >= rows0 x
reference columns [c0, c1)): V1's bias path (full tiles with the bias as a per-row offset chosen by one scalar test
per tile, the <= 2 tiles straddling c0 / c1 and the L % 32 tail with the per-element bias and mask) at one config
(BLOCK_M 128, as auto_kernel.py), plus the same fp16 range guard (V16 = V / 2^e_t per 32-key block, accumulator and
row sum in the frame of the last tile through alpha, P never scaled; e_t = 0 when max|V| <= 2000: V1's numerics) and
fp32 scalars (torch.compile's inductor passes fp64). The straddling
tiles go to the special loop in every CTA (V1 did so only in CTAs holding a target row): fewer instructions, same class.
_triton_bias(q, k, v, txtlen, reflen, logb) on (1, H, L, 128) bf16 views -> (1, H, L, 128)."""
import math

import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634


@triton.jit
def _v16(V, V16, VE, L, nblk, svh, svn, soh, son, BLOCK: tl.constexpr, D: tl.constexpr):
    """one BLOCK-key block of one K/V head: V16 = V / 2^e, VE = e (e = 0 when max|V| <= 2000 or not finite)."""
    blk = tl.program_id(0)
    hk = tl.program_id(1)
    offs_n = blk * BLOCK + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, D)
    m = offs_n[:, None] < L
    x = tl.load(V + hk * svh + offs_n[:, None] * svn + offs_d[None, :], mask=m, other=0.0).to(tl.float32)
    am = tl.max(tl.max(tl.abs(x), 1), 0)
    e = tl.where(am < float("inf"), tl.maximum(tl.math.ceil(tl.math.log2(am * (1.0 / 2000.0))), 0.0), 0.0)
    tl.store(V16 + hk * soh + offs_n[:, None] * son + offs_d[None, :], (x * tl.math.exp2(-e)).to(tl.float16), mask=m)
    tl.store(VE + hk * nblk + blk, e)


@triton.jit
def _pv(acc, alpha, p16, Vb, offs_n, offs_c, c_off, svn, kmask, MASK: tl.constexpr):
    if MASK:
        v = tl.load(Vb + offs_n[:, None] * svn + (c_off + offs_c)[None, :], mask=kmask[:, None], other=0.0)
    else:
        v = tl.load(Vb + offs_n[:, None] * svn + (c_off + offs_c)[None, :])
    return acc * alpha[:, None] + tl.dot(p16, v, out_dtype=tl.float16).to(tl.float32)


@triton.jit
def _tile(acc, acc2, l_i, m_i, c, q, Kb, Vb, VEb, start_n, off, offs_d, offs_c, L, skn, svn, c0, c1, qk_scale2, rbd,
          BLOCK_N: tl.constexpr, SPECIAL: tl.constexpr):
    """SPECIAL False: full tile, bias = per-row offset `off` (log2 units, scaled). True: per-element region bias
    (rbd, raw-logit units) and the key mask. acc and l_i are kept in the frame 2^-e of the last tile (c before it)."""
    offs_n = start_n + tl.arange(0, BLOCK_N)
    kmask = offs_n < L
    e = tl.load(VEb + start_n // BLOCK_N)
    if SPECIAL:
        k = tl.load(Kb + offs_n[None, :] * skn + offs_d[:, None], mask=kmask[None, :], other=0.0)
    else:
        k = tl.load(Kb + offs_n[None, :] * skn + offs_d[:, None])
    s = tl.dot(q, k)
    if SPECIAL:
        in_reg = (offs_n >= c0) & (offs_n < c1)
        s = s + tl.where(in_reg[None, :], rbd[:, None], 0.0)
        s = tl.where(kmask[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1) * qk_scale2)
        p = tl.math.exp2(tl.fma(s, qk_scale2, -(m_new + (e - e))[:, None]))
    else:
        m_new = tl.maximum(m_i, tl.max(s, 1) * qk_scale2 + off)
        p = tl.math.exp2(tl.fma(s, qk_scale2, (off - (m_new + (e - e)))[:, None]))
    alpha = tl.math.exp2(m_i - m_new + (c - e))  # softmax rescale and the frame change 2^-c -> 2^-e
    l_i = tl.fma(l_i, alpha, tl.sum(p, 1) * tl.math.exp2(-e))  # explicit: V1's contraction (e = 0 bit-identical)
    p16 = p.to(tl.float16)
    acc = _pv(acc, alpha, p16, Vb, offs_n, offs_c, 0, svn, kmask, SPECIAL)
    acc2 = _pv(acc2, alpha, p16, Vb, offs_n, offs_c, offs_c.shape[0], svn, kmask, SPECIAL)
    return acc, acc2, l_i, m_new, e


@triton.jit
def _attn_fwd(Q, K, V, O, VE, sqh, sqm, skh, skn, svh, svn, soh, som,
              L, nblk, c0, c1, rows0, bias2, qk_scale2,
              GROUP: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr):
    qk_scale2 = qk_scale2.to(tl.float32)  # fp64 when launched from torch.compile's inductor
    bias2 = bias2.to(tl.float32)
    pid_m = tl.program_id(0)
    hk = tl.program_id(1)  # K/V head
    h = hk * GROUP + tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    offs_c = tl.arange(0, D // 2)
    mq = offs_m < L
    Kb = K + hk * skh
    Vb = V + hk * svh
    VEb = VE + hk * nblk
    rb = tl.where(offs_m >= rows0, bias2, 0.0)
    rbd = rb / qk_scale2
    nt = L // BLOCK_N
    x0 = c0 // BLOCK_N
    x1 = c1 // BLOCK_N
    v0 = ((c0 % BLOCK_N != 0) & (x0 < nt)).to(tl.int32)
    v1 = ((c1 % BLOCK_N != 0) & (x1 < nt) & ((x1 != x0) | (v0 == 0))).to(tl.int32)
    n_main = nt - v0 - v1
    n_spec = v0 + v1 + (L % BLOCK_N != 0).to(tl.int32)
    q = tl.load(Q + h * sqh + offs_m[:, None] * sqm + offs_d[None, :], mask=mq[:, None], other=0.0)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D // 2], tl.float32)
    acc2 = tl.zeros([BLOCK_M, D // 2], tl.float32)
    c = qk_scale2 * 0.0  # frame exponent of acc and l_i (the last tile's e), loop-carried
    for t in range(0, n_main):
        j = t + v0 * (t >= x0).to(tl.int32)
        j = j + v1 * (j >= x1).to(tl.int32)
        start_n = j * BLOCK_N
        inside = (start_n >= c0) & (start_n + BLOCK_N <= c1)
        acc, acc2, l_i, m_i, c = _tile(acc, acc2, l_i, m_i, c, q, Kb, Vb, VEb, start_n, tl.where(inside, rb, 0.0), offs_d, offs_c,
                                    L, skn, svn, c0, c1, qk_scale2, rbd, BLOCK_N, False)
    for i in range(0, n_spec):
        start_n = tl.where(i < v0, x0, tl.where(i < v0 + v1, x1, nt)) * BLOCK_N
        acc, acc2, l_i, m_i, c = _tile(acc, acc2, l_i, m_i, c, q, Kb, Vb, VEb, start_n, rb, offs_d, offs_c,
                                    L, skn, svn, c0, c1, qk_scale2, rbd, BLOCK_N, True)
    Ob = O + h * soh + offs_m[:, None] * som
    tl.store(Ob + offs_c[None, :], (acc / l_i[:, None]).to(O.dtype.element_ty), mask=mq[:, None])
    tl.store(Ob + (D // 2 + offs_c)[None, :], (acc2 / l_i[:, None]).to(O.dtype.element_ty), mask=mq[:, None])


def _triton_bias(q, k, v, txtlen, reflen, logb):
    """q (1, H, L, 128), k/v (1, Hk, L, 128) bf16 views with unit last stride -> (1, H, L, 128)."""
    H, L, D = q.shape[1], q.shape[2], q.shape[3]
    Hk = k.shape[1]
    g = H // Hk
    nblk = triton.cdiv(L, 32)
    v16 = torch.empty_like(v, dtype=torch.float16)
    ve = torch.empty(Hk * nblk, device=v.device, dtype=torch.float32)
    _v16[(nblk, Hk)](v, v16, ve, L, nblk, v.stride(1), v.stride(2), v16.stride(1), v16.stride(2), BLOCK=32, D=D, num_warps=4)
    o = torch.empty_like(q, memory_format=torch.contiguous_format)
    refend = txtlen + reflen
    _attn_fwd[(triton.cdiv(L, 128), Hk, g)](
        q, k, v16, o, ve, q.stride(1), q.stride(2), k.stride(1), k.stride(2), v16.stride(1), v16.stride(2),
        o.stride(1), o.stride(2), L, nblk, txtlen, refend, refend, logb * _LOG2E, _LOG2E / math.sqrt(D),
        GROUP=g, BLOCK_M=128, BLOCK_N=32, D=D, num_warps=4, num_stages=2)
    return o
