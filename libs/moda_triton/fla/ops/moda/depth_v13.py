"""Same-token depth kernels shared by FDA v13 and MoDA v18.

All reductions are FP32. LSE uses log2, like the existing FDA/MoDA kernels.
L is the physical stride; ACTIVE is the number of slots that may be read.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _forward(
    Q, K, V, O, LSE, SEQ_O, SEQ_LSE, N,
    H: tl.constexpr, G: tl.constexpr, D: tl.constexpr, L: tl.constexpr,
    ACTIVE: tl.constexpr, PL: tl.constexpr, BT: tl.constexpr,
    SCALE: tl.constexpr, JOINT: tl.constexpr,
):
    token = tl.program_id(0) * BT + tl.arange(0, BT)
    h = tl.program_id(1)
    g, l, d = tl.arange(0, G), tl.arange(0, PL), tl.arange(0, D)
    qa = ((token[:, None] * G + g[None, :]) * H + h) * D
    q = tl.load(Q + qa[:, :, None, None] + d[None, None, None, :],
                token[:, None, None, None] < N, other=0).to(tl.float32)
    ka = ((token[:, None] * L + l[None, :]) * H + h) * D
    valid = (token[:, None] < N) & (l[None, :] < ACTIVE)
    k = tl.load(K + ka[:, None, :, None] + d[None, None, None, :],
                valid[:, None, :, None], other=0).to(tl.float32)
    v = tl.load(V + ka[:, None, :, None] + d[None, None, None, :],
                valid[:, None, :, None], other=0).to(tl.float32)
    score = tl.sum(q * k, 3) * (SCALE * 1.4426950408889634)
    score = tl.where(l[None, None, :] < ACTIVE, score, -float("inf"))
    m = tl.max(score, 2)
    la = (token[:, None] * G + g[None, :]) * H + h
    if JOINT:
        seq_lse = tl.load(SEQ_LSE + la, token[:, None] < N, other=0)
        m = tl.maximum(m, seq_lse)
    p = tl.exp2(score - m[:, :, None])
    z = tl.sum(p, 2)
    acc = tl.sum(p[:, :, :, None] * v, 2)
    if JOINT:
        keep = tl.exp2(seq_lse - m)
        seq_o = tl.load(SEQ_O + qa[:, :, None] + d[None, None, :],
                        token[:, None, None] < N, other=0).to(tl.float32)
        z += keep
        acc += keep[:, :, None] * seq_o
    tl.store(O + qa[:, :, None] + d[None, None, :], acc / z[:, :, None],
             token[:, None, None] < N)
    tl.store(LSE + la, m + tl.log2(z), token[:, None] < N)


@triton.jit
def _backward(
    Q, K, V, O, DO, LSE, DQ, DK, DV, SEQ_DQ, N,
    H: tl.constexpr, G: tl.constexpr, D: tl.constexpr, L: tl.constexpr,
    ACTIVE: tl.constexpr, PL: tl.constexpr, BT: tl.constexpr,
    SCALE: tl.constexpr, JOINT: tl.constexpr,
):
    token = tl.program_id(0) * BT + tl.arange(0, BT)
    h = tl.program_id(1)
    g, l, d = tl.arange(0, G), tl.arange(0, PL), tl.arange(0, D)
    qa = ((token[:, None] * G + g[None, :]) * H + h) * D
    q = tl.load(Q + qa[:, :, None, None] + d[None, None, None, :],
                token[:, None, None, None] < N, other=0).to(tl.float32)
    do = tl.load(DO + qa[:, :, None, None] + d[None, None, None, :],
                 token[:, None, None, None] < N, other=0).to(tl.float32)
    o = tl.load(O + qa[:, :, None, None] + d[None, None, None, :],
                token[:, None, None, None] < N, other=0).to(tl.float32)
    delta = tl.sum(do * o, 3)
    ka = ((token[:, None] * L + l[None, :]) * H + h) * D
    valid = (token[:, None] < N) & (l[None, :] < ACTIVE)
    k = tl.load(K + ka[:, None, :, None] + d[None, None, None, :],
                valid[:, None, :, None], other=0).to(tl.float32)
    v = tl.load(V + ka[:, None, :, None] + d[None, None, None, :],
                valid[:, None, :, None], other=0).to(tl.float32)
    lse = tl.load(LSE + (token[:, None] * G + g[None, :]) * H + h,
                  token[:, None] < N, other=0)
    score = tl.sum(q * k, 3) * (SCALE * 1.4426950408889634)
    p = tl.exp2(score - lse[:, :, None])
    p = tl.where(l[None, None, :] < ACTIVE, p, 0.)
    ds = p * (tl.sum(do * v, 3) - delta)
    if not JOINT and ACTIVE == 1:
        ds = tl.full((BT, G, PL), 0., tl.float32)
    dq = tl.sum(ds[:, :, :, None] * k, 2) * SCALE
    if JOINT:
        dq += tl.load(SEQ_DQ + qa[:, :, None] + d[None, None, :],
                      token[:, None, None] < N, other=0).to(tl.float32)
    dk = tl.sum(ds[:, :, :, None] * q, 1) * SCALE
    dv = tl.sum(p[:, :, :, None] * do, 1)
    tl.store(DQ + qa[:, :, None] + d[None, None, :], dq,
             token[:, None, None] < N)
    tl.store(DK + ka[:, :, None] + d[None, None, :], dk, valid[:, :, None])
    tl.store(DV + ka[:, :, None] + d[None, None, :], dv, valid[:, :, None])


def supported(q, k, v, group):
    return (
        q.is_cuda and q.dtype == k.dtype == v.dtype
        and q.dtype in (torch.float16, torch.bfloat16)
        and group in (1, 2, 4, 8)
        and q.shape[-1] == k.shape[-1] == v.shape[-1]
        and q.shape[-1] in (16, 32, 64, 128)
    )


def _launch(q, k, group, active):
    b, tq, h, d = q.shape
    t = tq // group
    l = k.shape[1] // t
    pl = triton.next_power_of_2(max(1, active))
    bt = max(1, min(4, 1024 // (group * pl * d)))
    if d == 64 and active <= 16:
        bt = 8
    return (triton.cdiv(b * t, bt), h), dict(
        H=h, G=group, D=d, L=l, ACTIVE=active, PL=pl, BT=bt, num_warps=4,
    )


def depth_forward(q, k, v, group, scale, active, seq_o=None, seq_lse=None):
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[:3], device=q.device, dtype=torch.float32)
    grid, meta = _launch(q, k, group, active)
    _forward[grid](q, k, v, out, lse, seq_o, seq_lse,
                   q.shape[0] * q.shape[1] // group,
                   SCALE=scale, JOINT=seq_o is not None, **meta)
    return out, lse


def depth_backward(q, k, v, out, grad, lse, group, scale, active, seq_dq=None):
    dq = torch.empty_like(q)
    # Inactive slots must be zero, including when their input contains NaNs.
    full = active == k.shape[1] // (q.shape[1] // group)
    alloc = torch.empty_like if full else torch.zeros_like
    dk, dv = alloc(k), alloc(v)
    grid, meta = _launch(q, k, group, active)
    _backward[grid](q, k, v, out, grad, lse, dq, dk, dv, seq_dq,
                    q.shape[0] * q.shape[1] // group,
                    SCALE=scale, JOINT=seq_dq is not None, **meta)
    return dq, dk, dv
