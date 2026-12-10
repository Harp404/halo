"""Triton kernels for Nemotron-H's gated RMS norm, ``weight * norm_per_group(x * silu(gate))``, as one autograd
function. One program normalizes one group of one row, with no atomic, so a run is repeatable; the group size is a
compile-time block, and the row count a runtime argument."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Rows one backward program takes: its share of the weight's gradient is one fp32 row of partial sums.
_ROWS_PER_PROGRAM = 64


@triton.jit
def _gated_norm_fwd_kernel(
    x_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    x_stride,
    gate_stride,
    features,
    group_size,
    eps,
    BLOCK: tl.constexpr,
):
    program = tl.program_id(0).to(tl.int64)
    groups = features // group_size
    row, offset = program // groups, (program % groups) * group_size
    cols = tl.arange(0, BLOCK)
    in_col = cols < group_size
    x = tl.load(x_ptr + row * x_stride + offset + cols, mask=in_col, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + row * gate_stride + offset + cols, mask=in_col, other=0.0).to(tl.float32)
    gated = x * gate * tl.sigmoid(gate)
    rstd = tl.rsqrt(tl.sum(gated * gated, axis=0) / group_size + eps)
    tl.store(rstd_ptr + program, rstd)
    # The eager form rounds the normalized value to the input's dtype before the weight.
    normalized = (gated * rstd).to(x_ptr.dtype.element_ty).to(tl.float32)
    weight = tl.load(weight_ptr + offset + cols, mask=in_col, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * features + offset + cols, (weight * normalized).to(out_ptr.dtype.element_ty), mask=in_col)


@triton.jit
def _gated_norm_bwd_kernel(
    grad_ptr,
    x_ptr,
    gate_ptr,
    weight_ptr,
    rstd_ptr,
    dx_ptr,
    dgate_ptr,
    dweight_ptr,
    rows,
    x_stride,
    gate_stride,
    features,
    group_size,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # s = x * silu(g), n = s * r, y = w * n: ds = r * dn - s * r^3 * mean(dn * s) with dn = dy * w. One program takes
    # one group over ROWS rows and writes that block's share of the weight's gradient.
    block, group = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    groups = features // group_size
    offset = group * group_size
    cols = tl.arange(0, BLOCK)
    in_col = cols < group_size
    weight = tl.load(weight_ptr + offset + cols, mask=in_col, other=0.0).to(tl.float32)
    dweight = tl.zeros((BLOCK,), dtype=tl.float32)
    for index in range(ROWS):
        row = block * ROWS + index
        if row < rows:
            rstd = tl.load(rstd_ptr + row * groups + group)
            x = tl.load(x_ptr + row * x_stride + offset + cols, mask=in_col, other=0.0).to(tl.float32)
            gate = tl.load(gate_ptr + row * gate_stride + offset + cols, mask=in_col, other=0.0).to(tl.float32)
            grad = tl.load(grad_ptr + row * features + offset + cols, mask=in_col, other=0.0).to(tl.float32)
            sigmoid = tl.sigmoid(gate)
            silu = gate * sigmoid
            gated = x * silu
            dweight += grad * (gated * rstd).to(x_ptr.dtype.element_ty).to(tl.float32)
            dnormalized = grad * weight
            coefficient = rstd * rstd * rstd * tl.sum(dnormalized * gated, axis=0) / group_size
            dgated = dnormalized * rstd - gated * coefficient
            dense = row * features + offset + cols
            tl.store(dx_ptr + dense, (dgated * silu).to(dx_ptr.dtype.element_ty), mask=in_col)
            dgate = dgated * x * sigmoid * (1.0 + gate * (1.0 - sigmoid))
            tl.store(dgate_ptr + dense, dgate.to(dgate_ptr.dtype.element_ty), mask=in_col)
    tl.store(dweight_ptr + block * features + offset + cols, dweight, mask=in_col)


def _rows(tensor: torch.Tensor, features: int) -> torch.Tensor:
    """``[rows, features]`` over ``tensor``, a view wherever its last dimension is dense, as in a column slice."""
    rows = tensor.reshape(-1, features)
    return rows if rows.stride(1) == 1 else rows.contiguous()


class _GroupedGatedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, group_size: int, eps: float):
        features = weight.numel()
        if x.shape[-1] != features or gate.shape != x.shape or features % group_size:
            raise ValueError(
                f"The gated norm takes x and gate of one shape ending in the weight's {features} features, split into "
                f"groups of {group_size}; got x {tuple(x.shape)} and gate {tuple(gate.shape)}."
            )
        ctx.shape, ctx.group_size = x.shape, group_size
        x, gate, weight = _rows(x, features), _rows(gate, features), weight.contiguous()
        out = torch.empty(x.shape, device=x.device, dtype=torch.promote_types(weight.dtype, x.dtype))
        rstd = torch.empty(x.shape[0] * (features // group_size), device=x.device, dtype=torch.float32)
        _gated_norm_fwd_kernel[(rstd.numel(),)](
            x, gate, weight, out, rstd, x.stride(0), gate.stride(0), features, group_size, eps,
            BLOCK=triton.next_power_of_2(group_size),
        )  # fmt: skip
        ctx.save_for_backward(x, gate, weight, rstd)
        return out.view(ctx.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, gate, weight, rstd = ctx.saved_tensors
        group_size = ctx.group_size
        features = weight.numel()
        grad_out = grad_out.reshape(-1, features).contiguous()
        dx = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        dgate = torch.empty(gate.shape, device=gate.device, dtype=gate.dtype)
        blocks = triton.cdiv(x.shape[0], _ROWS_PER_PROGRAM)
        dweight = torch.empty(blocks, features, device=x.device, dtype=torch.float32)
        _gated_norm_bwd_kernel[(blocks, features // group_size)](
            grad_out, x, gate, weight, rstd, dx, dgate, dweight, x.shape[0], x.stride(0), gate.stride(0), features,
            group_size, ROWS=_ROWS_PER_PROGRAM, BLOCK=triton.next_power_of_2(group_size),
        )  # fmt: skip
        dweight = dweight.sum(0).to(weight.dtype) if ctx.needs_input_grad[2] else None
        return dx.view(ctx.shape), dgate.view(ctx.shape), dweight, None, None


def grouped_gated_rms_norm(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, group_size: int, eps: float
) -> torch.Tensor:
    """``weight * (s * rsqrt(mean(s^2) + eps))`` per group of ``group_size`` features, with ``s = x * silu(gate)``, in
    fp32; the normalized value rounds to ``x``'s dtype before the weight, and the result takes the wider of the two
    dtypes, as upstream's eager form does."""
    return _GroupedGatedRMSNorm.apply(x, gate, weight, group_size, eps)
