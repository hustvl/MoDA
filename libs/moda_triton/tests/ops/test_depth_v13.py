"""FP32-reference regressions for FDA v13 / MoDA v18."""

import pytest
import torch

from fla.ops.moda.fda_v12 import parallel_fda as fda_old
from fla.ops.moda.fda_v13 import parallel_fda
from fla.ops.moda.moda_v17 import parallel_moda as moda_old
from fla.ops.moda.moda_v18 import parallel_moda


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def reference(q, k, v, kd, vd, group, scale, active, causal, joint):
    b, tq, h, d = q.shape
    t = tq // group
    lmax = kd.shape[1] // t
    qg = q.reshape(b, t, group, h, d).float()
    kg = kd.reshape(b, t, lmax, h, d)[:, :, :active].float()
    vg = vd.reshape(b, t, lmax, h, d)[:, :, :active].float()
    dep = torch.einsum("btghd,btlhd->btghl", qg, kg) * scale
    if joint:
        seq = torch.einsum("btghd,bshd->btghs", qg, k.float()) * scale
        if causal:
            pos = torch.arange(t, device=q.device)
            mask = (pos[:, None] < pos[None, :])[None, :, None, None, :]
            seq = seq.masked_fill(mask, -torch.inf)
        scores = torch.cat((seq, dep), -1)
    else:
        scores = dep
    lse = scores.logsumexp(-1) * 1.4426950408889634
    p = scores.softmax(-1)
    if joint:
        out = torch.einsum("btghs,bshd->btghd", p[..., :t], v.float())
        out = out + torch.einsum("btghl,btlhd->btghd", p[..., t:], vg)
    else:
        out = torch.einsum("btghl,btlhd->btghd", p, vg)
    return out.reshape(b, tq, h, d).to(q.dtype), lse.reshape(b, tq, h)


def assert_error(actual, expected, dtype, name):
    assert torch.isfinite(actual).all(), name
    err = (actual.float() - expected.float()).square().mean().sqrt()
    base = expected.float().square().mean().sqrt().clamp_min(1e-6)
    assert (err / base).item() < (0.009 if dtype == torch.bfloat16 else 0.0025), (
        name, (err / base).item()
    )


@pytest.mark.parametrize("joint", [False, True], ids=["FDA", "MoDA"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("group", [1, 2, 4, 8])
@pytest.mark.parametrize("depth", [1, 3, 16, 64])
def test_reference(joint, dtype, group, depth):
    torch.manual_seed(173 + group + depth)
    b, t, h, d = 2, 19, 2, 64
    make = lambda n: torch.randn(b, n, h, d, device="cuda", dtype=dtype, requires_grad=True)
    q, k, v, kd, vd = make(t * group), make(t), make(t), make(t * depth), make(t * depth)
    scale = 0.19
    causal = depth % 2 == 1
    fn = parallel_moda if joint else parallel_fda
    inputs = (q, k, v, kd, vd) if joint else (q, kd, vd)
    args = (q, k, v) if joint else (q,)
    kw = dict(cached_k=kd, cached_v=vd, scale=scale, moda_group_num=group,
              need_lse=True, warn_shape=False)
    if joint:
        kw["is_causal"] = causal
    out, lse = fn(*args, **kw)
    expected, expected_lse = reference(q, k, v, kd, vd, group, scale, depth, causal, joint)
    grad = torch.randn_like(out)
    actual_grads = torch.autograd.grad(out, inputs, grad)
    expected_grads = torch.autograd.grad(expected, inputs, grad)
    for name, a, e in zip(["out", "dq", "dk", "dv", "dkd", "dvd"],
                           [out, *actual_grads], [expected, *expected_grads]):
        assert_error(a, e, dtype, name)
    torch.testing.assert_close(lse, expected_lse, atol=.015, rtol=.002)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("group", [1, 4])
@pytest.mark.parametrize("active", [0, 3, 16])
def test_partial_depth_nan_suffix(dtype, group, active):
    torch.manual_seed(13)
    b, t, h, d, lmax = 1, 17, 2, 64, 64
    make = lambda n: torch.randn(b, n, h, d, device="cuda", dtype=dtype, requires_grad=True)
    q, k, v, kd, vd = make(t * group), make(t), make(t), make(t * lmax), make(t * lmax)
    with torch.no_grad():
        for x in (kd, vd):
            x.view(b, t, lmax, h, d)[:, :, active:].fill_(float("nan"))
    out, lse = parallel_moda(q, k, v, cached_k=kd, cached_v=vd, moda_group_num=group,
                            current_depth=active, need_lse=True)
    expected, el = reference(q, k, v, kd, vd, group, d ** -.5, active, True, True)
    grad = torch.randn_like(out)
    inputs = (q, k, v, kd, vd)
    ag, eg = torch.autograd.grad(out, inputs, grad), torch.autograd.grad(expected, inputs, grad)
    assert_error(out, expected, dtype, "out")
    torch.testing.assert_close(lse, el, atol=.015, rtol=.002)
    for a, e in zip(ag, eg):
        assert_error(a, e, dtype, "grad")
    for x in ag[-2:]:
        assert torch.count_nonzero(x.view(b, t, lmax, h, d)[:, :, active:]) == 0


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("dim", [16, 32, 128])
def test_head_first_and_dimension(joint, dim):
    torch.manual_seed(dim)
    b, t, h, l, g = 1, 13, 2, 3, 1
    make = lambda n: torch.randn(b, h, n, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q, k, v, kd, vd = make(t * g), make(t), make(t), make(t * l), make(t * l)
    args = (q, k, v) if joint else (q,)
    fn = parallel_moda if joint else parallel_fda
    actual = fn(*args, cached_k=kd, cached_v=vd, head_first=True)
    tensors = [x.transpose(1, 2) for x in (q, k, v, kd, vd)]
    expected, _ = reference(*tensors, g, dim ** -.5, l, True, joint)
    inputs = (q, k, v, kd, vd) if joint else (q, kd, vd)
    grad = torch.randn_like(actual)
    ag, eg = torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad)
    assert_error(actual, expected, q.dtype, "head_first")
    for a, e in zip(ag, eg):
        assert_error(a, e, q.dtype, "grad")


@pytest.mark.parametrize("joint", [False, True])
def test_fallback_matches_previous(joint):
    # Group 16 is outside the new kernel dispatch.
    b, t, h, d, l, g = 1, 16, 2, 64, 3, 16
    make = lambda n: torch.randn(b, n, h, d, device="cuda", dtype=torch.float16, requires_grad=True)
    q, k, v, kd, vd = make(t * g), make(t), make(t), make(t * l), make(t * l)
    args = (q, k, v) if joint else (q,)
    fn, old = (parallel_moda, moda_old) if joint else (parallel_fda, fda_old)
    inputs = (q, k, v, kd, vd) if joint else (q, kd, vd)
    kw = dict(cached_k=kd, cached_v=vd, moda_group_num=g)
    actual, expected = fn(*args, **kw), old(*args, **kw)
    grad = torch.randn_like(actual)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for a, e in zip(torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad)):
        torch.testing.assert_close(a, e, rtol=0, atol=0)


def test_custom_sequence_tiles():
    b, t, h, d, l, g = 1, 37, 2, 64, 3, 4
    make = lambda n: torch.randn(b, n, h, d, device="cuda", dtype=torch.float16, requires_grad=True)
    q, k, v, kd, vd = make(t * g), make(t), make(t), make(t * l), make(t * l)
    for active in (l, 1):
        out = parallel_moda(q, k, v, cached_k=kd, cached_v=vd, moda_group_num=g,
                            current_depth=active,
                            customized_BT=32, customized_BS=32,
                            customized_BT_backward=64, customized_BS_backward=16,
                            group_bs=32, group_warps=4)
        expected, _ = reference(q, k, v, kd, vd, g, d ** -.5, active, True, True)
        grad = torch.randn_like(out)
        inputs = (q, k, v, kd, vd)
        assert_error(out, expected, q.dtype, "custom out")
        for a, e in zip(torch.autograd.grad(out, inputs, grad), torch.autograd.grad(expected, inputs, grad)):
            assert_error(a, e, q.dtype, "custom grad")


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("group", [1, 4])
@pytest.mark.parametrize("t", [37, 257])
def test_repeated_compile(joint, group, t):
    # Each parametrized case has a different autograd/attention graph.
    torch._dynamo.reset()
    b, h, d, l = 1, 2, 64, 3
    make = lambda n: torch.randn(b, n, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q, k, v, kd, vd = make(t * group), make(t), make(t), make(t * l), make(t * l)
    if joint:
        def fn(q, k, v, kd, vd):
            return parallel_moda(q, k, v, cached_k=kd, cached_v=vd, moda_group_num=group)
        inputs = (q, k, v, kd, vd)
    else:
        def fn(q, kd, vd):
            return parallel_fda(q, cached_k=kd, cached_v=vd, moda_group_num=group)
        inputs = (q, kd, vd)
    compiled = torch.compile(fn, fullgraph=True)
    grad = torch.randn_like(q)
    for _ in range(3):
        a, e = compiled(*inputs), fn(*inputs)
        torch.testing.assert_close(a, e, rtol=0, atol=0)
        for x, y in zip(torch.autograd.grad(a, inputs, grad), torch.autograd.grad(e, inputs, grad)):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        with torch.no_grad():
            for x in inputs:
                x.add_(.001)
    torch._dynamo.reset()


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("scale", [-.125, 0., .25])
def test_scale(joint, scale):
    b, t, h, d, l, group = 1, 257, 2, 64, 3, 1
    make = lambda n: torch.randn(b, n, h, d, device="cuda", dtype=torch.float16, requires_grad=True)
    q, k, v, kd, vd = make(t), make(t), make(t), make(t * l), make(t * l)
    args = (q, k, v) if joint else (q,)
    inputs = (q, k, v, kd, vd) if joint else (q, kd, vd)
    fn = parallel_moda if joint else parallel_fda
    out = fn(*args, cached_k=kd, cached_v=vd, scale=scale)
    expected, _ = reference(q, k, v, kd, vd, group, scale, l, True, joint)
    grad = torch.randn_like(out)
    assert_error(out, expected, q.dtype, "scale")
    for a, e in zip(torch.autograd.grad(out, inputs, grad), torch.autograd.grad(expected, inputs, grad)):
        assert_error(a, e, q.dtype, "scale grad")
