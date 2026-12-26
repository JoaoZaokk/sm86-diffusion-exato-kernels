"""23/10: the attention kernel that goes into ComfyUI's attention.py (attention_auto): V1's no-bias path (V converted to
fp16 once, softmax scale folded into the exp2 FMA, full tiles unmasked, P.V over two D halves) at one config
(BLOCK_M 128, BLOCK_N 32, 4 warps, 2 stages), plus an fp16 range guard that never scales P:
- in the one bf16 -> fp16 pass over V, each 32-key block stores V / 2^e_t, e_t = max(0, ceil(log2(max|V_t| / 2000)))
  (0 for any block with max|V| <= 2000, then V16 is the plain conversion; inf/NaN blocks are not scaled, as in FA2),
  and e_t. Every 32-key fp16 P.V partial is then <= 32 * 2000 < 65504 (p <= 1).
- the accumulator and the row sum are kept in the frame 2^-e of the last tile: the frame change is folded into the
  rescale factor every tile already applies, alpha = exp2(m_i - m_new + (c - e_t)), c the previous tile's e, and the
  row sum adds sum(p) * 2^-e_t. O = acc / l, the frames cancel. With every e_t = 0 this is V1's arithmetic bit for bit.
  (An earlier version scaled P by a per-head 2^-sh instead: verif_cruzada 23/10 measured the P tail lost to fp16 with
  sh > 0, 4-39x FA2's error on synthetic long tails; this frame form has no P scaling.)
- p's exponent keeps "+ (e - e)" (= -m_new for the finite e): it makes the compiler issue the e load early (the
  variant without it measured +7 to +13 %).
- `tl` alias and fp32 scalar: torch.compile's inductor re-emits user Triton kernels in a file that imports
  triton.language as tl and passes Python floats as fp64.
One config: in a synthetic transformer layer around real captured q/k/v (block_sim*.py, verif_desempenho/camada.py,
23/10) BLOCK_M 128 was the fastest or tied on every shape; BLOCK_M 64 / 3 CTAs/SM and two heads per CTA, faster in
isolated timing on some shapes, were slower or tied per layer.
run(qv, kv, vv, ov, scale) on (B, H, N, D) views, bf16, D 128."""
import torch
import triton as _tr
import triton.language as tl

_AUTO_LOG2E = 1.4426950408889634


@_tr.jit
def _auto_v16_kernel(V, V16, VE, Lk, Hk, nblk, svb, svh, svn, sob, soh, son, BLOCK: tl.constexpr, D: tl.constexpr):
    """one BLOCK-key block of one (batch, K/V head): V16 = V / 2^e, VE = e (e = 0 when max|V| <= 2000 or not finite)."""
    blk = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // Hk
    hk = bh % Hk
    offs_n = blk * BLOCK + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, D)
    m = offs_n[:, None] < Lk
    x = tl.load(V + b * svb + hk * svh + offs_n[:, None] * svn + offs_d[None, :], mask=m, other=0.0).to(tl.float32)
    am = tl.max(tl.max(tl.abs(x), 1), 0)
    e = tl.where(am < float("inf"), tl.maximum(tl.math.ceil(tl.math.log2(am * (1.0 / 2000.0))), 0.0), 0.0)
    tl.store(V16 + b * sob + hk * soh + offs_n[:, None] * son + offs_d[None, :], (x * tl.math.exp2(-e)).to(tl.float16), mask=m)
    tl.store(VE + bh * nblk + blk, e)


@_tr.jit
def _auto_attn_tile(acc, acc2, l_i, m_i, c, q, Kb, Vb, VEb, start_n, offs_d, offs_c, Lk, skn, svn, qk_scale2,
                    BLOCK_N: tl.constexpr, D2: tl.constexpr, MASK: tl.constexpr):
    offs_n = start_n + tl.arange(0, BLOCK_N)
    kmask = offs_n < Lk
    e = tl.load(VEb + start_n // BLOCK_N)  # this block's V exponent (0 unless max|V| > 2000)
    if MASK:
        k = tl.load(Kb + offs_n[None, :] * skn + offs_d[:, None], mask=kmask[None, :], other=0.0)
    else:
        k = tl.load(Kb + offs_n[None, :] * skn + offs_d[:, None])
    s = tl.dot(q, k)
    if MASK:
        s = tl.where(kmask[None, :], s, float("-inf"))
    # softmax scale folded into the exp2 FMA (row max on the raw logits); P is never scaled
    m_new = tl.maximum(m_i, tl.max(s, 1) * qk_scale2)
    p = tl.math.exp2(tl.fma(s, qk_scale2, -(m_new + (e - e))[:, None]))
    alpha = tl.math.exp2(m_i - m_new + (c - e))  # softmax rescale and the frame change 2^-c -> 2^-e
    l_i = tl.fma(l_i, alpha, tl.sum(p, 1) * tl.math.exp2(-e))  # explicit: V1's contraction (e = 0 bit-identical)
    p16 = p.to(tl.float16)
    # P.V over the two D halves (register peak), fp16 accumulate per tile (full-rate HMMA on GeForce Ampere)
    if MASK:
        v = tl.load(Vb + offs_n[:, None] * svn + offs_c[None, :], mask=kmask[:, None], other=0.0)
    else:
        v = tl.load(Vb + offs_n[:, None] * svn + offs_c[None, :])
    acc = acc * alpha[:, None] + tl.dot(p16, v, out_dtype=tl.float16).to(tl.float32)
    if MASK:
        v = tl.load(Vb + offs_n[:, None] * svn + (D2 + offs_c)[None, :], mask=kmask[:, None], other=0.0)
    else:
        v = tl.load(Vb + offs_n[:, None] * svn + (D2 + offs_c)[None, :])
    acc2 = acc2 * alpha[:, None] + tl.dot(p16, v, out_dtype=tl.float16).to(tl.float32)
    return acc, acc2, l_i, m_new, e


@_tr.jit
def _auto_attn_fwd(Q, K, V, O, VE,
                   sqb, sqh, sqm, skb, skh, skn, svb, svh, svn, sob, soh, som,
                   Hk, Lq, Lk, nblk, qk_scale2,
                   GROUP: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr):
    qk_scale2 = qk_scale2.to(tl.float32)  # fp64 when launched from torch.compile's inductor
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // Hk
    hk = bh % Hk
    h = hk * GROUP + tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    offs_c = tl.arange(0, D // 2)
    mq = offs_m < Lq
    Kb = K + b * skb + hk * skh
    Vb = V + b * svb + hk * svh
    VEb = VE + bh * nblk
    nt = Lk // BLOCK_N
    q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqm + offs_d[None, :], mask=mq[:, None], other=0.0)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D // 2], tl.float32)
    acc2 = tl.zeros([BLOCK_M, D // 2], tl.float32)
    c = qk_scale2 * 0.0  # frame exponent of acc and l_i (the last tile's e), loop-carried
    for t in range(0, nt):  # full tiles: no per-element masking
        acc, acc2, l_i, m_i, c = _auto_attn_tile(acc, acc2, l_i, m_i, c, q, Kb, Vb, VEb, t * BLOCK_N, offs_d, offs_c, Lk, skn, svn,
                                                 qk_scale2, BLOCK_N, D // 2, False)
    for start_n in range(nt * BLOCK_N, Lk, BLOCK_N):  # the Lk % BLOCK_N tail, at most once
        acc, acc2, l_i, m_i, c = _auto_attn_tile(acc, acc2, l_i, m_i, c, q, Kb, Vb, VEb, start_n, offs_d, offs_c, Lk, skn, svn,
                                                 qk_scale2, BLOCK_N, D // 2, True)
    Ob = O + b * sob + h * soh + offs_m[:, None] * som
    tl.store(Ob + offs_c[None, :], (acc / l_i[:, None]).to(O.dtype.element_ty), mask=mq[:, None])
    tl.store(Ob + (D // 2 + offs_c)[None, :], (acc2 / l_i[:, None]).to(O.dtype.element_ty), mask=mq[:, None])


def _auto_v16_host(vv):
    v16 = torch.empty_like(vv, dtype=torch.float16)  # keeps the view's dense strides ((B, N, H, D) storage stays)
    B, Hk, Lk, D = vv.shape
    nblk = _tr.cdiv(Lk, 32)
    ve = torch.empty(B * Hk * nblk, device=vv.device, dtype=torch.float32)
    _auto_v16_kernel[(nblk, B * Hk)](vv, v16, ve, Lk, Hk, nblk, vv.stride(0), vv.stride(1), vv.stride(2),
                                       v16.stride(0), v16.stride(1), v16.stride(2), BLOCK=32, D=D, num_warps=4)
    return v16, ve, nblk


def run(qv, kv, vv, ov, scale):
    B, H, Lq, D = qv.shape
    Hk, Lk = kv.shape[1], kv.shape[2]
    v16, ve, nblk = _auto_v16_host(vv)
    _auto_attn_fwd[(_tr.cdiv(Lq, 128), B * Hk, H // Hk)](
        qv, kv, v16, ov, ve,
        qv.stride(0), qv.stride(1), qv.stride(2), kv.stride(0), kv.stride(1), kv.stride(2),
        v16.stride(0), v16.stride(1), v16.stride(2), ov.stride(0), ov.stride(1), ov.stride(2),
        Hk, Lq, Lk, nblk, scale * _AUTO_LOG2E,
        GROUP=H // Hk, BLOCK_M=128, BLOCK_N=32, D=D, num_warps=4, num_stages=2)
    return ov
