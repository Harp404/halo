"""``relu(x) ** 2`` as one Triton pass each way, bit for bit transformers' ``ReLUSquaredActivation``: its forward
squares the ReLU in the input's dtype, and its backward rounds ``grad * 2·relu(x)`` once, as autograd's ``pow``
backward does, then zeroes it where the ReLU is not positive. Backward keeps the input only."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Elements per program: a power of two that keeps an H200 or B200 streaming at this element width.
_BLOCK = 4096


@triton.jit
def _relu_squared_fwd_kernel(x_ptr, y_ptr, numel, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_range = offsets < numel
    x = tl.load(x_ptr + offsets, mask=in_range, other=0.0)
    # ``x <= 0`` rather than a max, so a NaN stays NaN as under ``torch.relu``.
    relu = tl.where(x <= 0, 0.0, x.to(tl.float32))
    tl.store(y_ptr + offsets, (relu * relu).to(y_ptr.dtype.element_ty), mask=in_range)


@triton.jit
def _relu_squared_bwd_kernel(x_ptr, dy_ptr, dx_ptr, numel, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_range = offsets < numel
    x = tl.load(x_ptr + offsets, mask=in_range, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offsets, mask=in_range, other=0.0).to(tl.float32)
    # 2·relu(x) is exact in the input's dtype; the product rounds once, as ``pow``'s backward does.
    dx = tl.where(x <= 0, 0.0, dy * (2.0 * x))
    tl.store(dx_ptr + offsets, dx.to(dx_ptr.dtype.element_ty), mask=in_range)


class _ReluSquared(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        ctx.save_for_backward(x)
        if x.numel() == 0:
            return y
        _relu_squared_fwd_kernel[(triton.cdiv(x.numel(), _BLOCK),)](x, y, x.numel(), BLOCK=_BLOCK)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        dy = dy.contiguous()
        dx = torch.empty_like(x)
        if x.numel() == 0:
            return dx
        _relu_squared_bwd_kernel[(triton.cdiv(x.numel(), _BLOCK),)](x, dy, dx, x.numel(), BLOCK=_BLOCK)
        return dx


def relu_squared(x: torch.Tensor) -> torch.Tensor:
    """``relu(x) ** 2`` on a CUDA tensor, in ``x``'s dtype, through one kernel each way."""
    return _ReluSquared.apply(x)
