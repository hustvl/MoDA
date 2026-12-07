# FDA v13 and MoDA v18

```python
from fla.ops.moda import parallel_fda_v13, parallel_moda_v18

out = parallel_fda_v13(q, cached_k=depth_k, cached_v=depth_v,
                      moda_group_num=group)
out = parallel_moda_v18(q, k, v, cached_k=depth_k, cached_v=depth_v,
                       moda_group_num=group, current_depth=valid_slots,
                       is_causal=True)
```

Q is `[B,T*G,H,D]`; sequence KV is `[B,T,H,D]`; depth KV is
`[B,T*L_max,H,D]`. Grouping is folded into Q's time dimension. Each query
reads only its own token's depth slots. MoDA normalizes sequence and depth
together in one softmax. `need_lse=True` returns log2 LSE, as in v12/v17;
LSE is diagnostic and does not have a backward.

FDA v13 computes same-token depth attention and fuses delta, dQ, dK, dV,
and group reduction in one backward kernel with FP32 accumulation. Its
forward retains the v12 Tensor Core path for dense grouped shapes where
that is faster.

MoDA v18 reuses v17's Tensor Core sequence kernels and dense grouped
forward. Ungrouped larger/deeper attention uses PyTorch FlashAttention
for the sequence and merges depth using the shared LSE. Sequence backward
uses the joint output and LSE; a fused depth backward adds the depth dQ
and computes depth dKV. Partially occupied buffers read only valid slots,
and all inactive depth gradients are zero, including for NaN-filled slots.
Nonpositive scales use the Tensor Core sequence path because FlashAttention
does not preserve finite results for those scales.

Fast paths support CUDA FP16/BF16, G=1/2/4/8, equal Q/K/V dimensions
16/32/64/128, and up to 128 active depth slots. Other cases use the
previous implementations with their original limitations. `g` and
`cu_seqlens` remain unsupported. FDA's `head_first` option and MoDA's
`head_first`, arbitrary scale, causal/noncausal, and `current_depth`
semantics are preserved. Outputs remain time first even with head-first
inputs, matching the previous API.

`parallel_fda` now exports v13. Explicit v12 and v13 exports are available.
The existing unversioned `parallel_moda` still exports v14; v17 and v18
remain explicitly selectable. BlaGPT depth scaling and DeiT MoDA default
to backend `"v18"` and reuse the existing v17 cache lifecycle. Parameter
names and checkpoint shapes are unchanged. The v16 chunk-visible variant
retains its distinct visibility rules.

MoDA v18 honors `customized_BT/BS` for Tensor Core forward and
`customized_BT_backward/BS_backward` for sequence backward. `group_bs` and
`group_warps` tune grouped sequence dKV. FDA's legacy tuning arguments and
MoDA's `depth_bs/depth_warps` are retained for API compatibility; same-token
depth kernels use internal block sizes instead of the legacy matrix tiles.

CUDA regressions:

```bash
PYTHONPATH=libs/moda_triton python -m pytest \
    libs/moda_triton/tests/ops/test_depth_v13.py -q
```
