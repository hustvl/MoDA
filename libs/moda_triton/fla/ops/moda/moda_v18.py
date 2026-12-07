"""MoDA v18: joint softmax with same-token depth gradients.

Reuses v17's Tensor Core sequence kernels. For ungrouped attention,
FlashAttention computes the sequence and the depth kernel merges its output
and LSE into the same softmax. Grouped dense forward keeps the fused v17 path.
Physical depth capacity and valid depth are independent.
"""

import warnings

import torch
import triton

from . import moda_v17 as legacy
from .depth_v13 import depth_backward, depth_forward, supported
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, contiguous


def _tensor_forward(q, k, v, kd, vd, scale, group, causal, active, bt=None, bs=None):
    b, t, h, d = k.shape
    bt, bs = 64 if bt is None else bt, 64 if bs is None else bs
    assert bt % group == 0, "customized_BT must be divisible by moda_group_num"
    out = torch.empty(q.shape[:3] + (v.shape[-1],), device=q.device, dtype=v.dtype)
    lse = torch.empty(q.shape[:3], device=q.device, dtype=torch.float32)
    legacy.parallel_moda_fwd_kernel[(1, triton.cdiv(q.shape[1], bt), b * h)](
        q=q, k=k, v=v, o=out, g_cumsum=None, lse=lse,
        cached_k=kd, cached_v=vd, L=0 if kd is None else kd.shape[1] // t,
        L_cur=active, moda_group_num=group, scale=scale,
        cu_seqlens=None, chunk_indices=None, B=b, T=q.shape[1], H=h, HQ=h, G=1,
        K=d, V=v.shape[-1], BT=bt, BS=bs, BK=max(16, triton.next_power_of_2(d)),
        BV=max(16, triton.next_power_of_2(v.shape[-1])),
        IS_CAUSAL=causal, num_warps=4,
    )
    return out, lse


def _flash_forward(q, k, v, scale, causal):
    flash = torch.ops.aten._scaled_dot_product_flash_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        0.0, causal, False, scale=scale,
    )
    out = flash[0].transpose(1, 2).contiguous()
    lse = flash[1].transpose(1, 2).contiguous() * 1.4426950408889634
    return out, lse, flash[2:8]


def _sequence_backward(q, k, v, out, lse, grad, scale, group, causal, tuning):
    """Launch existing sequence kernels without allocating depth work buffers."""
    b, t, h, d = k.shape
    bt = 32 if tuning[2] is None else tuning[2]
    bs = 32 if tuning[3] is None else tuning[3]
    assert bt % group == 0, "customized_BT_backward must be divisible by moda_group_num"
    meta = dict(B=b, H=h, HQ=h, G=1, K=d, V=d, BT=bt, BS=bs,
                BK=max(16, triton.next_power_of_2(d)), BV=max(16, triton.next_power_of_2(d)),
                scale=scale, moda_group_num=group, cu_seqlens=None,
                chunk_indices=None, IS_CAUSAL=causal)
    delta = legacy.parallel_moda_bwd_preprocess(out, grad)
    dq = torch.empty_like(q, dtype=torch.float32)
    grid = (1, triton.cdiv(q.shape[1], bt), b * h)
    legacy.parallel_moda_bwd_kernel_dq[grid](
        q=q, k=k, v=v, do=grad, dq=dq, lse=lse, delta=delta,
        g_cumsum=None, dg_cumsum=None, cached_k=None, cached_v=None,
        L=0, L_cur=0, T=q.shape[1], num_warps=4, **meta,
    )
    if group > 1:
        # The kernel writes every valid element; zero initialization is unnecessary.
        dkg = torch.empty((b, t, h, group, d), device=q.device, dtype=torch.float32)
        dvg = torch.empty_like(dkg)
        group_meta = dict(meta)
        group_meta["BS"] = 64 if tuning[4] is None else tuning[4]
        legacy.parallel_attn_bwd_kernel_dkv_group_parallel[
            (1, triton.cdiv(t, bt), b * h * group)
        ](
            q=q, k=k, v=v, do=grad, dk=dkg, dv=dvg, lse=lse, delta=delta,
            T_kv=t, T_q=q.shape[1], MoDA_G=group,
            num_warps=2 if tuning[5] is None else tuning[5], **group_meta,
        )
        dk, dv = dkg.sum(3).to(k.dtype), dvg.sum(3).to(v.dtype)
    else:
        dk, dv = torch.empty_like(k), torch.empty_like(v)
        legacy.parallel_attn_bwd_kernel_dkv[(1, triton.cdiv(t, bt), b * h)](
            q=q, k=k, v=v, do=grad, dk=dk, dv=dv, lse=lse, delta=delta,
            g_cumsum=None, dg_cumsum=None, T=t, num_warps=4, **meta,
        )
    return dq, dk, dv


class ParallelMixtureOfDepthAttentionFunction(torch.autograd.Function):
    @staticmethod
    @contiguous
    @autocast_custom_fwd
    def forward(ctx, q, k, v, kd, vd, scale, group, causal, active, tuning, training):
        ctx.flash = (
            group == 1 and scale > 0 and all(x is None for x in tuning[:4])
            and (k.shape[1] > 128 or active >= 8)
            and (training or k.shape[1] < 2048 or active < kd.shape[1] // k.shape[1])
        )
        if ctx.flash:
            seq_out, seq_lse, aux = _flash_forward(q, k, v, scale, causal)
            out, lse = depth_forward(q, kd, vd, group, scale, active, seq_out, seq_lse)
            ctx.save_for_backward(q, k, v, kd, vd, out, lse, *aux[:2], *aux[4:])
            ctx.max_qk = aux[2:4]
        else:
            # A sparse physical buffer is cheaper as sequence + active-only depth.
            lmax = kd.shape[1] // k.shape[1]
            if active < lmax:
                seq_out, seq_lse = _tensor_forward(
                    q, k, v, None, None, scale, group, causal, 0, *tuning[:2],
                )
                out, lse = depth_forward(q, kd, vd, group, scale, active, seq_out, seq_lse)
            else:
                out, lse = _tensor_forward(q, k, v, kd, vd, scale, group, causal, active, *tuning[:2])
            ctx.save_for_backward(q, k, v, kd, vd, out, lse)
        ctx.meta = scale, group, causal, active, tuning
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    @contiguous
    @autocast_custom_bwd
    def backward(ctx, grad, _):
        q, k, v, kd, vd, out, lse = ctx.saved_tensors[:7]
        scale, group, causal, active, tuning = ctx.meta
        if ctx.flash:
            cum_q, cum_k, seed, offset = ctx.saved_tensors[7:]
            dq, dk, dv = torch.ops.aten._scaled_dot_product_flash_attention_backward(
                grad.transpose(1, 2), q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                out.transpose(1, 2), lse.transpose(1, 2).contiguous() * 0.6931471805599453,
                cum_q, cum_k, *ctx.max_qk, 0.0, causal, seed, offset, scale=scale,
            )
            dq = dq.transpose(1, 2).contiguous()
            dk, dv = dk.transpose(1, 2), dv.transpose(1, 2)
        else:
            dq, dk, dv = _sequence_backward(q, k, v, out, lse, grad, scale, group, causal, tuning)
        dq, dkd, dvd = depth_backward(q, kd, vd, out, grad, lse, group, scale, active, dq)
        return dq, dk, dv, dkd, dvd, None, None, None, None, None, None


def parallel_moda(
    q, k, v, g=None, cached_k=None, cached_v=None, scale=None, cu_seqlens=None,
    moda_group_num=1, is_causal=True, head_first=False, need_lse=False,
    return_depth_grads=True, warn_shape=True, current_depth=None,
    customized_BT=None, customized_BS=None, customized_BT_backward=None,
    customized_BS_backward=None, group_bs=None, group_warps=None,
    depth_bs=None, depth_warps=None,
):
    """Drop-in v17 API, including folded GQA, arbitrary scale and log2 LSE."""
    assert g is None and cu_seqlens is None, "g/cu_seqlens are not supported"
    if head_first:
        q, k, v = [x.transpose(1, 2) for x in (q, k, v)]
        if cached_k is not None and cached_v is not None:
            cached_k, cached_v = [x.transpose(1, 2) for x in (cached_k, cached_v)]
    elif warn_shape and q.shape[1] < q.shape[2]:
        warnings.warn("MoDA input may be head_first; set head_first=True.")
    b, t, h, d = k.shape
    assert moda_group_num > 0 and q.shape == (b, t * moda_group_num, h, d)
    assert v.shape[:3] == (b, t, h)
    assert (cached_k is None) == (cached_v is None), "Pass both cached_k and cached_v"
    tuning = (customized_BT, customized_BS, customized_BT_backward,
              customized_BS_backward, group_bs, group_warps, depth_bs, depth_warps)
    use_depth = cached_k is not None
    if use_depth:
        assert t > 0 and cached_k.shape[1] > 0 and cached_k.shape[1] % t == 0
        assert cached_k.shape[0] == cached_v.shape[0] == b
        assert cached_k.shape[2:] == (h, d)
        assert cached_v.shape[:3] == cached_k.shape[:3]
        assert cached_v.shape[-1] == v.shape[-1]
        lmax = cached_k.shape[1] // t
        active = lmax if current_depth is None else int(current_depth)
        assert 0 <= active <= lmax, "current_depth must lie in [0,L_max]"
    else:
        active = 0
    fast = (
        use_depth and supported(q, cached_k, cached_v, moda_group_num)
        and k.dtype == v.dtype == q.dtype and active <= 128
        and torch.version.hip is None and torch.cuda.get_device_capability(q.device)[0] >= 8
    )
    if not fast:
        return legacy.parallel_moda(
            q, k, v, cached_k=cached_k, cached_v=cached_v, scale=scale,
            moda_group_num=moda_group_num, is_causal=is_causal, need_lse=need_lse,
            return_depth_grads=return_depth_grads, warn_shape=False,
            current_depth=current_depth, customized_BT=customized_BT,
            customized_BS=customized_BS, customized_BT_backward=customized_BT_backward,
            customized_BS_backward=customized_BS_backward, group_bs=group_bs,
            group_warps=group_warps, depth_bs=depth_bs, depth_warps=depth_warps,
        )
    if not return_depth_grads and (cached_k.requires_grad or cached_v.requires_grad):
        warnings.warn("Depth gradients are still computed and returned.")
    out, lse = ParallelMixtureOfDepthAttentionFunction.apply(
        q, k, v, cached_k, cached_v, d ** -0.5 if scale is None else scale,
        moda_group_num, is_causal, active, tuning,
        torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v, cached_k, cached_v)),
    )
    return (out, lse) if need_lse else out
