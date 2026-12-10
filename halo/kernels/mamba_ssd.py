"""Triton kernels for the two elementwise ends of a Mamba-2 head's SSD form around fla's scan: the value ``x·dt`` the
scan reads and the ``D·x`` skip added to its output, each an autograd function. One program takes one token's
``[heads, head_dim]`` tile and reduces over ``head_dim`` alone, so a run is repeatable; ``x`` is read in place through
its row stride, as the conv's output split leaves it."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _tile(heads, head_dim, HEADS: tl.constexpr, HEAD_DIM: tl.constexpr):
    head = tl.arange(0, HEADS)
    dim = tl.arange(0, HEAD_DIM)
    return head, head[:, None] * head_dim + dim[None, :], (head[:, None] < heads) & (dim[None, :] < head_dim)


@triton.jit
def _scaled_value_fwd_kernel(
    x_ptr, dt_ptr, v_ptr, x_stride, heads, head_dim, HEADS: tl.constexpr, HEAD_DIM: tl.constexpr
):
    token = tl.program_id(0).to(tl.int64)
    head, cells, in_cell = _tile(heads, head_dim, HEADS, HEAD_DIM)
    x = tl.load(x_ptr + token * x_stride + cells, mask=in_cell, other=0.0).to(tl.float32)
    dt = tl.load(dt_ptr + token * heads + head, mask=head < heads, other=0.0)
    v = x * dt[:, None]
    tl.store(v_ptr + token * heads * head_dim + cells, v.to(v_ptr.dtype.element_ty), mask=in_cell)


@triton.jit
def _scaled_value_bwd_kernel(
    dv_ptr, x_ptr, dt_ptr, dx_ptr, ddt_ptr, x_stride, heads, head_dim, HEADS: tl.constexpr, HEAD_DIM: tl.constexpr
):
    token = tl.program_id(0).to(tl.int64)
    head, cells, in_cell = _tile(heads, head_dim, HEADS, HEAD_DIM)
    dense = token * heads * head_dim + cells
    dv = tl.load(dv_ptr + dense, mask=in_cell, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + token * x_stride + cells, mask=in_cell, other=0.0).to(tl.float32)
    dt = tl.load(dt_ptr + token * heads + head, mask=head < heads, other=0.0)
    tl.store(dx_ptr + dense, (dv * dt[:, None]).to(dx_ptr.dtype.element_ty), mask=in_cell)
    tl.store(ddt_ptr + token * heads + head, tl.sum(dv * x, axis=1), mask=head < heads)


@triton.jit
def _skip_fwd_kernel(
    scan_ptr, x_ptr, d_ptr, out_ptr, x_stride, heads, head_dim, HEADS: tl.constexpr, HEAD_DIM: tl.constexpr
):
    token = tl.program_id(0).to(tl.int64)
    head, cells, in_cell = _tile(heads, head_dim, HEADS, HEAD_DIM)
    dense = token * heads * head_dim + cells
    scan = tl.load(scan_ptr + dense, mask=in_cell, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + token * x_stride + cells, mask=in_cell, other=0.0).to(tl.float32)
    d = tl.load(d_ptr + head, mask=head < heads, other=0.0).to(tl.float32)
    tl.store(out_ptr + dense, (scan + d[:, None] * x).to(out_ptr.dtype.element_ty), mask=in_cell)


@triton.jit
def _skip_bwd_kernel(
    grad_ptr,
    x_ptr,
    d_ptr,
    dscan_ptr,
    dx_ptr,
    dd_ptr,
    x_stride,
    heads,
    head_dim,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head, cells, in_cell = _tile(heads, head_dim, HEADS, HEAD_DIM)
    dense = token * heads * head_dim + cells
    grad = tl.load(grad_ptr + dense, mask=in_cell, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + token * x_stride + cells, mask=in_cell, other=0.0).to(tl.float32)
    d = tl.load(d_ptr + head, mask=head < heads, other=0.0).to(tl.float32)
    tl.store(dscan_ptr + dense, grad.to(dscan_ptr.dtype.element_ty), mask=in_cell)
    tl.store(dx_ptr + dense, (grad * d[:, None]).to(dx_ptr.dtype.element_ty), mask=in_cell)
    tl.store(dd_ptr + token * heads + head, tl.sum(grad * x, axis=1), mask=head < heads)


def _token_rows(x: torch.Tensor) -> torch.Tensor:
    """``[tokens, heads * head_dim]`` over ``[..., heads, head_dim]`` ``x``, a view wherever each token's tile is
    dense."""
    rows = x.reshape(-1, x.shape[-2] * x.shape[-1])
    return rows if rows.stride(1) == 1 else rows.contiguous()


def _blocks(x: torch.Tensor) -> dict[str, int]:
    return {"HEADS": triton.next_power_of_2(x.shape[-2]), "HEAD_DIM": triton.next_power_of_2(x.shape[-1])}


class _ScaledValue(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, dt: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        heads, head_dim = x.shape[-2:]
        if dt.shape != x.shape[:-1] or dt.dtype != torch.float32:
            raise ValueError(
                f"The scaled value takes an fp32 dt of x's {tuple(x.shape[:-1])} leading shape; got {dt.dtype} "
                f"{tuple(dt.shape)}."
            )
        rows, dt = _token_rows(x), dt.contiguous()
        v = torch.empty(x.shape, device=x.device, dtype=dtype)
        _scaled_value_fwd_kernel[(rows.shape[0],)](
            rows, dt, v, rows.stride(0), heads, head_dim, **_blocks(x)
        )  # fmt: skip
        ctx.save_for_backward(rows, dt)
        ctx.shape = x.shape
        return v

    @staticmethod
    @once_differentiable
    def backward(ctx, dv: torch.Tensor):
        rows, dt = ctx.saved_tensors
        heads, head_dim = ctx.shape[-2:]
        dx = torch.empty(ctx.shape, device=rows.device, dtype=rows.dtype)
        ddt = torch.empty_like(dt)
        _scaled_value_bwd_kernel[(rows.shape[0],)](
            dv.contiguous(), rows, dt, dx, ddt, rows.stride(0), heads, head_dim, **_blocks(dx)
        )  # fmt: skip
        return dx, ddt, None


class _Skip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scan: torch.Tensor, x: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
        heads, head_dim = x.shape[-2:]
        if scan.shape != x.shape or D.shape != (heads,):
            raise ValueError(
                f"The skip takes a scan output of x's shape {tuple(x.shape)} and one D per head ({heads}); got "
                f"{tuple(scan.shape)} and {tuple(D.shape)}."
            )
        rows, scan = _token_rows(x), scan.contiguous()
        out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        _skip_fwd_kernel[(rows.shape[0],)](scan, rows, D, out, rows.stride(0), heads, head_dim, **_blocks(x))
        ctx.save_for_backward(rows, D)
        ctx.shape, ctx.scan_dtype = x.shape, scan.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        rows, D = ctx.saved_tensors
        heads, head_dim = ctx.shape[-2:]
        dscan = torch.empty(ctx.shape, device=rows.device, dtype=ctx.scan_dtype)
        dx = torch.empty(ctx.shape, device=rows.device, dtype=rows.dtype)
        dd = torch.empty(rows.shape[0], heads, device=rows.device, dtype=torch.float32)
        _skip_bwd_kernel[(rows.shape[0],)](
            grad.contiguous(), rows, D, dscan, dx, dd, rows.stride(0), heads, head_dim, **_blocks(dx)
        )  # fmt: skip
        return dscan, dx, dd.sum(0).to(D.dtype)


def scaled_value(x: torch.Tensor, dt: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``(x * dt[..., None])`` in fp32, stored in ``dtype``, for ``[..., heads, head_dim]`` ``x`` and an fp32 ``dt`` of
    its leading shape."""
    return _ScaledValue.apply(x, dt, dtype)


def ssd_skip(scan: torch.Tensor, x: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
    """``scan + D[:, None] * x`` in fp32 for ``[..., heads, head_dim]`` ``scan`` and ``x`` and a per-head ``D``."""
    return _Skip.apply(scan, x, D)
