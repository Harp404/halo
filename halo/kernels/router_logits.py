"""A linear layer with fp32 logits from half-precision inputs, its forward on the tensor cores at fp32's accuracy: each
product splits its fp32 operands into a TF32 high part and a remainder and sums three TF32 dots (``tf32x3``), where
``F.linear`` on fp32 operands under the pinned ``highest`` precision runs on the CUDA cores, and no fp32 copy of the
input is made or kept. The weight's gradient runs the same way, its token axis cut into fixed slices summed in order so a
run is repeatable; the input's is ``F.linear``'s own fp32 matmul."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_CONFIGS = [
    triton.Config({"BM": bm, "BN": bn, "BK": bk}, num_warps=warps, num_stages=stages)
    for bm, bn, bk in (
        (64, 64, 64),
        (64, 128, 64),
        (128, 64, 32),
        (128, 128, 32),
        (64, 64, 32),
    )
    for warps in (4, 8)
    for stages in (2, 3, 4)
]
# Slices of the token axis the weight's gradient sums, whatever the token count, so a step's length tunes and compiles
# no new variant. On an H200 at Lightning's 8,192 tokens, 2,688 wide and 128 experts, 16 ran it in 135 us against
# 187.5 for F.linear's backward on the fp32 copy it keeps.
_WEIGHT_GRAD_SPLITS = 16
# A token count divisible by 16 and one that is not: between them every variant a step can compile.
WARM_TOKEN_COUNTS = (4096, 4095)


# Tuned per output width and split only: the forward's M and the weight gradient's K are the step's token count, so a
# step of another length tunes nothing. K keeps Triton's divisible-by-16 specialization, which vectorizes its loads, so a
# token count compiles one of two variants; a load warm-up runs both (WARM_TOKEN_COUNTS).
@triton.autotune(configs=_CONFIGS, key=["N", "SPLIT"])
@triton.jit(do_not_specialize=["M"])
def _tf32x3_matmul_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K, a_m, a_k, b_k, b_n, SPLIT: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):  # fmt: skip
    """``c[split] = a[:, slice] @ b[slice, :]`` in fp32 over the ``split``-th of ``SPLIT`` equal slices of ``K``."""
    pid_m, pid_n, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    span = tl.cdiv(K, SPLIT)
    first, last = split * span, tl.minimum(split * span + span, K)
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k in range(first, last, BK):
        ks = k + tl.arange(0, BK)
        in_k = ks < last
        a = tl.load(a_ptr + rows[:, None].to(tl.int64) * a_m + ks[None, :].to(tl.int64) * a_k,
                    mask=(rows[:, None] < M) & in_k[None, :], other=0.0)  # fmt: skip
        b = tl.load(b_ptr + ks[:, None].to(tl.int64) * b_k + cols[None, :].to(tl.int64) * b_n,
                    mask=in_k[:, None] & (cols[None, :] < N), other=0.0)  # fmt: skip
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32x3")
    out = c_ptr + split.to(tl.int64) * M * N + rows[:, None].to(tl.int64) * N + cols[None, :]
    tl.store(out, acc, mask=(rows[:, None] < M) & (cols[None, :] < N))


def _matmul(a: torch.Tensor, b: torch.Tensor, split: int = 1) -> torch.Tensor:
    """``a @ b`` in fp32 for 2-D ``a`` and ``b`` of any strides, the reduction cut into ``split`` slices summed in
    order."""
    (M, K), N = a.shape, b.shape[1]
    out = torch.empty(split, M, N, device=a.device, dtype=torch.float32)

    def grid(meta):
        return (triton.cdiv(M, meta["BM"]), triton.cdiv(N, meta["BN"]), split)

    _tf32x3_matmul_kernel[grid](
        a,
        b,
        out,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        SPLIT=split,
    )
    return out[0] if split == 1 else out.sum(0)


class _RouterLogits(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        rows = x.reshape(-1, x.shape[-1])
        ctx.save_for_backward(rows, weight)
        ctx.shape = x.shape
        return _matmul(rows, weight.t()).view(*x.shape[:-1], weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        rows, weight = ctx.saved_tensors
        grad = grad.reshape(-1, weight.shape[0]).float()
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = (grad @ weight.float()).to(rows.dtype).view(ctx.shape)
        if ctx.needs_input_grad[1]:
            dw = _matmul(grad.t(), rows, split=_WEIGHT_GRAD_SPLITS).to(weight.dtype)
        return dx, dw


def router_logits(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``F.linear(x.float(), weight.float())`` on CUDA tensor cores at fp32's accuracy; the gradients take ``x``'s and
    ``weight``'s dtypes, as that expression's do."""
    return _RouterLogits.apply(x, weight)
