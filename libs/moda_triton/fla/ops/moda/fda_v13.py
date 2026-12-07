"""FDA v13: same-token depth attention with fused FP32 backward.

The v12 Tensor Core forward remains useful for grouped dense depth.
Unsupported shapes retain the v12 implementation and API.
"""

import warnings

import torch
import triton

from . import fda_v12 as legacy
from .depth_v13 import depth_backward, depth_forward, supported
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, contiguous


def _tensor_forward(q, k, v, group, scale):
    b, tq, h, d = q.shape
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[:3], device=q.device, dtype=torch.float32)
    legacy.parallel_fda_fwd_kernel[(1, triton.cdiv(tq, 64), b * h)](
        q=q, o=out, g_cumsum=None, lse=lse, cached_k=k, cached_v=v,
        L=k.shape[1] // (tq // group), moda_group_num=group, scale=scale,
        cu_seqlens=None, chunk_indices=None, B=b, T=tq, H=h, HQ=h, G=1,
        K=d, V=d, BT=64, BS=64, BK=d, BV=d, num_warps=4,
    )
    return out, lse


class ParallelFlashDepthAttentionFunction(torch.autograd.Function):
    @staticmethod
    @contiguous
    @autocast_custom_fwd
    def forward(ctx, q, k, v, group, scale):
        active = k.shape[1] // (q.shape[1] // group)
        if group >= 4 and q.shape[-1] == 64 and active > 1:
            out, lse = _tensor_forward(q, k, v, group, scale)
        else:
            out, lse = depth_forward(q, k, v, group, scale, active)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.meta = group, scale, active
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    @contiguous
    @autocast_custom_bwd
    def backward(ctx, grad, _):
        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv = depth_backward(q, k, v, out, grad, lse, *ctx.meta)
        return dq, dk, dv, None, None


def parallel_fda(
    q, k=None, v=None, g=None, cached_k=None, cached_v=None, scale=None,
    cu_seqlens=None, moda_group_num=1, head_first=False, need_lse=False,
    return_depth_grads=True, warn_shape=True, customized_BT=None,
    customized_BS=None, customized_BT_backward=None, customized_BS_backward=None,
    group_bs=None, group_warps=None, depth_bs=None, depth_warps=None,
):
    """Drop-in v12 API: output [B,T*G,H,D], log2 LSE [B,T*G,H]."""
    assert k is None and v is None, "FDA requires cached_k/v, without legacy k/v"
    assert g is None and cu_seqlens is None, "g/cu_seqlens are not supported"
    assert cached_k is not None and cached_v is not None, "FDA requires cached_k/v"
    if head_first:
        q, cached_k, cached_v = [x.transpose(1, 2) for x in (q, cached_k, cached_v)]
    elif warn_shape and q.shape[1] < q.shape[2]:
        warnings.warn("FDA input may be head_first; set head_first=True.")
    b, tq, h, d = q.shape
    assert moda_group_num > 0 and tq > 0 and tq % moda_group_num == 0
    t = tq // moda_group_num
    assert cached_k.shape[:1] == cached_v.shape[:1] == (b,)
    assert cached_k.shape[2:] == (h, d) and cached_v.shape[2] == h
    assert cached_k.shape[1] % t == 0 and cached_k.shape[1] > 0
    assert cached_v.shape[1] == cached_k.shape[1]
    active = cached_k.shape[1] // t
    if not supported(q, cached_k, cached_v, moda_group_num) or active > 128:
        return legacy.parallel_fda(
            q, cached_k=cached_k, cached_v=cached_v, scale=scale,
            moda_group_num=moda_group_num, need_lse=need_lse,
            return_depth_grads=return_depth_grads, warn_shape=False,
            customized_BT=customized_BT, customized_BS=customized_BS,
            customized_BT_backward=customized_BT_backward,
            customized_BS_backward=customized_BS_backward,
            group_bs=group_bs, group_warps=group_warps,
            depth_bs=depth_bs, depth_warps=depth_warps,
        )
    if not return_depth_grads and (cached_k.requires_grad or cached_v.requires_grad):
        warnings.warn("Depth gradients are still computed and returned.")
    out, lse = ParallelFlashDepthAttentionFunction.apply(
        q, cached_k, cached_v, moda_group_num, d ** -0.5 if scale is None else scale,
    )
    return (out, lse) if need_lse else out
