"""The open reference of AmpereInt8Attention: the exact arithmetic of the kernels, slow and readable.

Every kernel (Triton prototype, native CUDA) is checked against this file; a change of method changes this file
first. Inputs are (B, N, H, D) views (any strides), D = 128, fp16 or bf16; heads_q a multiple of heads_kv (GQA:
query head h reads key/value head h // (heads_q // heads_kv)).

Per (batch, head, channel), over all tokens of the call:
    qbar, kbar, vbar   means of q, k, v;   vmax, vmin   extremes of v.
Q and K (scores in the log2 domain, mul = scale * log2(e)):
    xq = (q - qbar) H              H: orthonormal Sylvester Hadamard matrix of order 128 (exact for dot products)
    xk = (k - kbar) H
    sq = max|xq| / 127 per token,  qi = floor(xq / sq + 0.5)   (INT8)
    sk = max|xk| / 127 per token,  ki = floor(xk / sk + 0.5)   (INT8)
    bias = qbar . (k - kbar) per key          (exact fp32; the q-dependent terms that are constant per query drop out
                                               of softmax: q.k = (q-qbar).(k-kbar) + qbar.(k-kbar) + const(q))
    s = (qi . ki) * sq * sk * mul + bias * mul
V:
    c = 2^ceil(log2(max(vmax - vbar, vbar - vmin) / 8)) per channel, so |(v - vbar) / c| <= 8
    vh = fp16((v - vbar) / c)
Softmax and PV, key blocks of block_n keys in order (32 in the native kernel and in the Triton prototype):
    m' = max(m, rowmax(s_blk));  alpha = exp2(m - m');  p = fp16(exp2(fp16(s_blk - m')))  (p_exp="f16": the kernel's
    ex2.approx.f16x2, two lanes per instruction, takes the exponent in fp16; p_exp="f32": exponent in fp32)
    l = l * alpha + sum(p)
    pv = p @ vh_blk accumulated in fp16, one rounding per 16 keys (two k16 tensor-core steps)
    acc = acc * alpha + pv  (fp32)
out = acc / l * c + vbar

Accumulators (method since 2026-10-08): o_acc="fp16" (default) accumulates each block's PV apart in fp16 and adds it
to O (fp16) once, O * alpha + PV; "fp16_direct" makes O itself the PV accumulator (faster, but it rounds the whole O
every 8 keys: 0.0141 median / 0.0586 worst head on 8.4k-token image-edit attention against 0.0051 / 0.0174);
"fp32" keeps O in fp32; mma_k=8: the sm86 HMMA m16n8k16 with an fp16 accumulator rounds
after every 8 keys (measured 2026-10-08: kernel x oracle 0.0003-0.0006 with mma_k=8, 0.0017-0.0036 with 16);
l_sum="mma"
takes the row sum from the tensor core (P @ ones, rounded per k16 step like PV); o_acc="fp16" keeps acc in fp16
across blocks (one rounding per block, acc * alpha + pv). The Triton prototype uses l_sum="fp32", o_acc="fp32",
block_n=32.
PV in INT8 (pv="i8", block_n=64, o_acc="fp32": the native kernel with AIA_PV=i8, measured 2026-10-08), V per token,
not centred: st = max|v| / 127 per token (v_channel="none"; "rms" / "amax" divide by a channel scale first),
vq = floor(v / st + 0.5); per key block, with hs = s + log2 st:
    G = rowmax(hs_blk);  m' = max(m, G)  (the reference is the maximum of G, not of s: one exponential per score)
    e = 255 * 2^(hs - G) in fp32;  pu = round(e) (u8, nearest-even)
    l = l * alpha + 2^(G - m') / 255 * sum(e / st)   (= sum 2^(s - m'), from the unquantised e)
    acc = acc * alpha + (pu @ vq) * 2^(G - m') / 255   (pu @ vq exact in int32)
out = acc / l. Centring V before this per-token quantisation fails (worst head 0.06-0.13 on block-0 heads of
Qwen-Image 2.1, where centred tokens spread over many scales and P' = p * st loses the small ones).
Rejected PV in INT8 (pv="u8s8", kept to reproduce the measurement: on 50 real dumps the worst head reaches 0.25-1.4): V centred and quantised per
channel, vi = floor((v - vbar) / cv8 + 0.5) with cv8 = max|v - vbar| / 127; P as uint8, pu = floor(p / ps * 255 + 0.5)
with ps = 1 (p_scale="running", p relative to the running max) or ps = the block's row maximum (p_scale="block");
pv = (pu @ vi) exact in int32, times ps / 255 * cv8; l sums the same quantised weights; out = acc / l + vbar.
"""
import math

import torch

HEAD_DIM = 128
BLOCK_N = 32  # the native kernel's key block (AIA_BLOCK_N=64 overrides it, experimentally)
LOG2E = 1.4426950408889634
LOG2_255 = math.log2(255.0)

_hadamard = {}


def hadamard(device):
    if device not in _hadamard:
        m = torch.ones(1, 1, dtype=torch.float64)
        while m.shape[0] < HEAD_DIM:
            m = torch.cat([torch.cat([m, m], 1), torch.cat([m, -m], 1)], 0)
        _hadamard[device] = (m / math.sqrt(HEAD_DIM)).to(device=device, dtype=torch.float32)
    return _hadamard[device]


def quantize_rows(x):
    """x (..., N, 128) fp32 -> INT8 values (kept in fp32) and the per-row scale."""
    s = (x.abs().amax(-1) / 127.0).clamp_min(1e-20)
    return torch.floor(x / s[..., None] + 0.5), s


def attention(q, k, v, scale=None, block_n=BLOCK_N, pv="fp16", p_scale="running", l_sum="mma", o_acc="fp16", center_q=True, mma_k=8,
              p_exp="f16", v_channel="none"):
    """q (B, Nq, Hq, 128), k and v (B, Nkv, Hkv, 128) -> (B, Nq, Hq, 128) in q's dtype."""
    B, Nq, Hq, D = q.shape
    Nkv, Hkv = k.shape[1], k.shape[2]
    assert D == HEAD_DIM and Hq % Hkv == 0 and v.shape == k.shape
    mul = (scale or 1.0 / math.sqrt(D)) * LOG2E
    Hm = hadamard(q.device)
    rep = Hq // Hkv
    # (B, H, N, D) fp32; GQA expands K/V statistics per query head where they meet q (the bias)
    qf = q.float().transpose(1, 2)
    kf = k.float().transpose(1, 2)
    vf = v.float().transpose(1, 2)
    qbar, kbar, vbar = qf.mean(2, keepdim=True), kf.mean(2, keepdim=True), vf.mean(2, keepdim=True)
    if not center_q:  # candidate: q.k = q.(k - kbar) + const(q); no per-key bias
        qbar = torch.zeros_like(qbar)
    qi, sq = quantize_rows((qf - qbar) @ Hm)
    kc = kf - kbar
    ki, sk = quantize_rows(kc @ Hm)
    bias = torch.einsum("bhnd,bhd->bhn", kc.repeat_interleave(rep, 1), qbar[:, :, 0]) * mul  # (B, Hq, Nkv)
    amp = torch.maximum(vf.amax(2, keepdim=True) - vbar, vbar - vf.amin(2, keepdim=True))
    c = torch.exp2(torch.ceil(torch.log2(amp.clamp_min(1e-20) / 8.0)))
    if pv == "fp16":
        vh = ((vf - vbar) / c).half()
    elif pv == "i8":  # v = t[channel] * s[token] * vq, not centred; s folds into P; t = 1, rms or amax per channel
        if v_channel == "none":
            c = torch.ones_like(vbar)
        elif v_channel == "rms":
            c = vf.pow(2).mean(2, keepdim=True).sqrt().clamp_min(1e-20)
        else:
            c = vf.abs().amax(2, keepdim=True).clamp_min(1e-20)
        vn = vf / c
        st = (vn.abs().amax(-1) / 127.0).clamp_min(1e-30)  # (B, Hkv, Nkv)
        vh = torch.floor(vn / st[..., None] + 0.5)
        vbar = torch.zeros_like(vbar)
        st = st.repeat_interleave(rep, 1)
    else:
        c = ((vf - vbar).abs().amax(2, keepdim=True) / 127.0).clamp_min(1e-20)  # cv8, per channel
        vh = torch.floor((vf - vbar) / c + 0.5)
    ki, sk, vh = (t.repeat_interleave(rep, 1) for t in (ki, sk, vh))
    sqm = sq * mul
    m = torch.full((B, Hq, Nq), -float("inf"), device=q.device)
    l = torch.zeros(B, Hq, Nq, device=q.device)
    acc = torch.zeros(B, Hq, Nq, D, device=q.device)
    for start in range(0, Nkv, block_n):
        end = min(start + block_n, Nkv)
        dots = qi @ ki[:, :, start:end].transpose(-1, -2)  # exact: |sum| <= 128 * 127^2 < 2^24
        s = dots * (sqm[..., None] * sk[:, :, None, start:end]) + bias[:, :, None, start:end]
        m_new = torch.maximum(m, s.amax(-1))
        alpha = torch.exp2(m - m_new)
        if pv == "fp16":
            x = s - m_new[..., None]
            p = torch.exp2(x.half().float() if p_exp == "f16" else x).half()
            if o_acc == "fp16_direct":  # O itself is the mma accumulator: rescaled in fp16, rounded per k16 step
                blk = (acc * alpha.half().float()[..., None]).half()
            else:
                blk = torch.zeros(B, Hq, Nq, D, device=q.device, dtype=torch.float16)
            lsum = torch.zeros(B, Hq, Nq, device=q.device, dtype=torch.float16)
            for k0 in range(start, end, mma_k):  # fp16 accumulator, one rounding per mma_k keys
                k1 = min(k0 + mma_k, end)
                pk = p[..., k0 - start:k1 - start].float()
                blk = (pk @ vh[:, :, k0:k1].float() + blk.float()).half()
                lsum = (pk.sum(-1) + lsum.float()).half()
            # l_sum="mma": the row sum as P @ ones on the tensor core, rounded like PV; "fp32": exact sum of fp16 P
            l = l * alpha + (lsum.float() if l_sum == "mma" else p.float().sum(-1))
            blk = blk.float()
        elif pv == "i8":
            # hs = s + log2 s_token; G its row maximum in the block; e = 255 * 2^(hs - G) in fp32, pu = round(e) (u8,
            # nearest-even); the running reference is the maximum of G over the blocks (any reference normalises);
            # l = l * alpha + 2^(G - m') / 255 * sum(e / s_token) = l * alpha + sum 2^(s - m'), from the unquantised e
            stb = st[:, :, None, start:end]
            hs = s + torch.log2(stb)
            G = hs.amax(-1, keepdim=True)
            m_new = torch.maximum(m, G[..., 0])
            alpha = torch.exp2(m - m_new)
            e = torch.exp2(hs - G + LOG2_255)
            pu = torch.round(e)
            F = torch.exp2(G - m_new[..., None]) / 255.0
            l = l * alpha + F[..., 0] * (e / stb).sum(-1)
            blk = (pu @ vh[:, :, start:end]) * F  # integers < 2^24: exact in fp32
        else:
            p = torch.exp2(s - m_new[..., None])
            ps = p.amax(-1, keepdim=True) if p_scale == "block" else torch.ones_like(p[..., :1])
            pu = torch.floor(p / ps * 255.0 + 0.5)
            l = l * alpha + (pu.sum(-1, keepdim=True) * ps / 255.0)[..., 0]
            blk = (pu @ vh[:, :, start:end]) * (ps / 255.0)  # integers < 2^24: exact in fp32
        if o_acc == "fp16_direct":
            acc = blk
        elif o_acc == "fp16":  # O kept in fp16 registers across blocks: alpha in fp16, one rounding per block
            acc = (acc * alpha.half().float()[..., None] + blk).half().float()
        else:
            acc = acc * alpha[..., None] + blk
        m = m_new
    out = acc / l[..., None] * c.repeat_interleave(rep, 1) + vbar.repeat_interleave(rep, 1)
    return out.transpose(1, 2).to(q.dtype)


def exact(q, k, v, scale=None):
    """fp32 attention, the error reference: (B, Nq, Hq, D) in fp32."""
    rep = q.shape[2] // k.shape[2]
    qf, kf, vf = (t.float().transpose(1, 2) for t in (q, k, v))
    kf, vf = kf.repeat_interleave(rep, 1), vf.repeat_interleave(rep, 1)
    return torch.nn.functional.scaled_dot_product_attention(qf, kf, vf, scale=scale).transpose(1, 2)
