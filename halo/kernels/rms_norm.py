"""RMSNorm with a weight, ``x * rsqrt(mean(x²) + eps) * w`` in fp32 stored in the input's dtype, as one Triton kernel
each way: the forward keeps each row's ``rstd``, and the backward writes the input's gradient and one fp32 row of the
weight's per block of rows, summed at once, so a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Rows and warps of one program each way. On an H200 at Lightning's 8,192 x 2,688 bf16 rows, 1 row of 4 warps ran the
# forward in 25.2 us against torch's fused 31.0; 32 rows of 8 warps the backward in 52.1 us, keeping the weight's
# per-block partials to 256 rows where fewer rows per program left several times as many to sum.
_FWD_ROWS, _FWD_WARPS = 1, 4
_BWD_ROWS, _BWD_WARPS = 32, 8


@triton.jit
def _rms_norm_fwd_kernel(
    x_ptr, w_ptr, y_ptr, rstd_ptr, rows, width, eps, ROWS: tl.constexpr, BLOCK: tl.constexpr
):  # fmt: skip
    cols = tl.arange(0, BLOCK)
    in_cols = cols < width
    w = tl.load(w_ptr + cols, mask=in_cols, other=0.0).to(tl.float32)
    for i in tl.static_range(ROWS):
        row = tl.program_id(0).to(tl.int64) * ROWS + i
        if row < rows:
            x = tl.load(x_ptr + row * width + cols, mask=in_cols, other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
            tl.store(rstd_ptr + row, rstd)
            tl.store(y_ptr + row * width + cols, (x * rstd * w).to(y_ptr.dtype.element_ty), mask=in_cols)


@triton.jit
def _rms_norm_bwd_kernel(
    dy_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, dw_ptr, rows, width, ROWS: tl.constexpr, BLOCK: tl.constexpr
):  # fmt: skip
    """``dx = rstd * (w·dy - x · rstd² · mean(w·dy·x))``; the block's share of ``dw = sum(dy · x · rstd)``."""
    block = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    in_cols = cols < width
    w = tl.load(w_ptr + cols, mask=in_cols, other=0.0).to(tl.float32)
    dw = tl.zeros([BLOCK], dtype=tl.float32)
    for i in tl.static_range(ROWS):
        row = block * ROWS + i
        if row < rows:
            x = tl.load(x_ptr + row * width + cols, mask=in_cols, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + row * width + cols, mask=in_cols, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row)
            normed = x * rstd
            wdy = w * dy
            dx = rstd * (wdy - normed * (tl.sum(wdy * normed, axis=0) / width))
            tl.store(dx_ptr + row * width + cols, dx.to(dx_ptr.dtype.element_ty), mask=in_cols)
            dw += dy * normed
    tl.store(dw_ptr + block * width + cols, dw, mask=in_cols)


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        rows = x.reshape(-1, x.shape[-1])
        if not rows.is_contiguous():
            rows = rows.contiguous()
        count, width = rows.shape
        y = torch.empty_like(rows)
        rstd = torch.empty(count, device=x.device, dtype=torch.float32)
        block = triton.next_power_of_2(width)
        _rms_norm_fwd_kernel[(triton.cdiv(count, _FWD_ROWS),)](
            rows, weight, y, rstd, count, width, eps, ROWS=_FWD_ROWS, BLOCK=block, num_warps=_FWD_WARPS
        )
        ctx.save_for_backward(rows, weight, rstd)
        ctx.shape = x.shape
        return y.view(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor):
        rows, weight, rstd = ctx.saved_tensors
        count, width = rows.shape
        dy = dy.reshape(count, width).contiguous()
        dx = torch.empty_like(rows)
        blocks = triton.cdiv(count, _BWD_ROWS)
        dw = torch.empty(blocks, width, device=rows.device, dtype=torch.float32)
        block = triton.next_power_of_2(width)
        _rms_norm_bwd_kernel[(blocks,)](
            dy, rows, weight, rstd, dx, dw, count, width, ROWS=_BWD_ROWS, BLOCK=block, num_warps=_BWD_WARPS
        )
        return dx.view(ctx.shape), dw.sum(0).to(weight.dtype), None


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``x * rsqrt(mean(x², -1) + eps) * weight`` in fp32, stored in ``x``'s dtype, on CUDA."""
    return _RMSNorm.apply(x, weight, eps)
