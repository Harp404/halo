"""Nemotron-H's Mamba mixer from in_proj's output to its gated norm as one autograd function: the causal conv, the
time step, the value ``x·dt``, the grouped SSD scan, then ``weight * norm_per_group((y + D·x) * silu(gate))`` in one
kernel, stored in the projection's dtype. Backward inverts the norm and the skip in one kernel and writes in_proj's
output gradient, gate, conv input and time step alike, into one buffer, so no split concatenates it back. One
program reduces one norm group of one row, so a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

from halo.kernels.grouped_ssd_scan import grouped_scan_backward, grouped_scan_forward
from halo.kernels.mamba_conv import conv_forward
from halo.kernels.mamba_ssd import scaled_value

# Rows one backward program takes: its share of the norm weight's and D's gradients is one fp32 row of partial sums.
_ROWS_PER_PROGRAM = 32
# Heads one value/time-step backward program takes. On an H200 at Lightning's 8,192 tokens, 16 heads of 32 rows ran the
# kernel in 77 us against 161 us for all 64 heads of 64 rows, the fastest of 4 to 64 heads and 16 to 64 rows.
_HEADS_PER_PROGRAM = 16
# Warps of one forward norm program, one norm group of one token: on an H200 at Lightning's 8,192 tokens, 2 ran it in
# 66.8 us against 94.2 for Triton's default 4, and 69.0, 154.7 and 304.9 for 1, 8 and 16.
_NORM_FWD_WARPS = 2


@triton.jit
def _skip_norm_fwd_kernel(
    o_ptr,
    x_ptr,
    d_ptr,
    gate_ptr,
    weight_ptr,
    y_ptr,
    rstd_ptr,
    x_stride,
    gate_stride,
    features,
    group_size,
    head_dim,
    eps,
    BLOCK: tl.constexpr,
):
    program = tl.program_id(0).to(tl.int64)
    groups = features // group_size
    row, cols = program // groups, (program % groups) * group_size + tl.arange(0, BLOCK)
    in_col = cols < ((program % groups) + 1) * group_size
    o = tl.load(o_ptr + row * features + cols, mask=in_col, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row * x_stride + cols, mask=in_col, other=0.0).to(tl.float32)
    d = tl.load(d_ptr + cols // head_dim, mask=in_col, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + row * gate_stride + cols, mask=in_col, other=0.0).to(tl.float32)
    gated = (o + d * x) * gate * tl.sigmoid(gate)
    rstd = tl.rsqrt(tl.sum(gated * gated, axis=0) / group_size + eps)
    tl.store(rstd_ptr + program, rstd)
    weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * features + cols, (weight * gated * rstd).to(y_ptr.dtype.element_ty), mask=in_col)


@triton.jit
def _skip_norm_bwd_kernel(
    dy_ptr,
    o_ptr,
    x_ptr,
    d_ptr,
    gate_ptr,
    weight_ptr,
    rstd_ptr,
    do_ptr,
    dx_ptr,
    dgate_ptr,
    dweight_ptr,
    dd_ptr,
    rows,
    x_stride,
    dx_stride,
    gate_stride,
    dgate_stride,
    partial_stride,
    features,
    group_size,
    head_dim,
    ROWS: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    # s = o + D x, n = s silu(g) r, y = w n: dn = dy w, ds_gated = r dn - gated r^3 mean(dn gated), ds = ds_gated silu.
    block, group = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    groups = features // group_size
    cols = group * group_size + tl.arange(0, HEADS_PER_GROUP * HEAD_DIM)
    d = tl.load(d_ptr + cols // head_dim).to(tl.float32)
    weight = tl.load(weight_ptr + cols).to(tl.float32)
    dweight = tl.zeros((HEADS_PER_GROUP * HEAD_DIM,), dtype=tl.float32)
    dd = tl.zeros((HEADS_PER_GROUP,), dtype=tl.float32)
    for index in range(ROWS):
        row = block * ROWS + index
        if row < rows:
            rstd = tl.load(rstd_ptr + row * groups + group)
            o = tl.load(o_ptr + row * features + cols).to(tl.float32)
            x = tl.load(x_ptr + row * x_stride + cols).to(tl.float32)
            gate = tl.load(gate_ptr + row * gate_stride + cols).to(tl.float32)
            dy = tl.load(dy_ptr + row * features + cols).to(tl.float32)
            sigmoid = tl.sigmoid(gate)
            silu = gate * sigmoid
            summed = o + d * x
            gated = summed * silu
            dweight += dy * gated * rstd
            dnormalized = dy * weight
            coefficient = rstd * rstd * rstd * tl.sum(dnormalized * gated, axis=0) / group_size
            dgated = dnormalized * rstd - gated * coefficient
            dsummed = dgated * silu
            dgate = dgated * summed * sigmoid * (1.0 + gate * (1.0 - sigmoid))
            tl.store(dgate_ptr + row * dgate_stride + cols, dgate.to(dgate_ptr.dtype.element_ty))
            tl.store(do_ptr + row * features + cols, dsummed.to(do_ptr.dtype.element_ty))
            tl.store(dx_ptr + row * dx_stride + cols, (dsummed * d).to(dx_ptr.dtype.element_ty))
            dd += tl.sum(tl.reshape(dsummed * x, (HEADS_PER_GROUP, HEAD_DIM)), axis=1)
    tl.store(dweight_ptr + block * partial_stride + cols, dweight)
    tl.store(dd_ptr + block * partial_stride + group * HEADS_PER_GROUP + tl.arange(0, HEADS_PER_GROUP), dd)


@triton.jit
def _time_step_fwd_kernel(
    raw_ptr, bias_ptr, a_log_ptr, dt_ptr, g_ptr, raw_stride, heads, low, high, HEADS: tl.constexpr
):
    """``dt = clamp(softplus(raw + bias))`` and the log gate ``g = -exp(A_log) * dt``, fp32, rounding where upstream's
    ops on a bf16 ``raw`` round: the sum and the softplus."""
    token = tl.program_id(0).to(tl.int64)
    head = tl.arange(0, HEADS)
    in_head = head < heads
    raw = tl.load(raw_ptr + token * raw_stride + head, mask=in_head, other=0.0)
    summed = (raw.to(tl.float32) + tl.load(bias_ptr + head, mask=in_head, other=0.0).to(tl.float32)).to(raw.dtype)
    summed = summed.to(tl.float32)
    # torch's softplus: the input itself past its threshold of 20.
    softplus = tl.where(summed > 20.0, summed, libdevice.log1p(tl.exp(summed))).to(raw.dtype).to(tl.float32)
    dt = tl.minimum(tl.maximum(softplus, low), high)
    tl.store(dt_ptr + token * heads + head, dt, mask=in_head)
    a = -tl.exp(tl.load(a_log_ptr + head, mask=in_head, other=0.0).to(tl.float32))
    tl.store(g_ptr + token * heads + head, a * dt, mask=in_head)


@triton.jit
def _value_and_time_step_bwd_kernel(
    dv_ptr,
    x_ptr,
    dx_ptr,
    raw_ptr,
    draw_ptr,
    bias_ptr,
    a_log_ptr,
    dt_ptr,
    dg_ptr,
    dbias_ptr,
    da_log_ptr,
    tokens,
    x_stride,
    dx_stride,
    raw_stride,
    draw_stride,
    partial_stride,
    heads,
    head_dim,
    low,
    high,
    ROWS: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """For one block of rows and ``HEADS`` of its heads: adds ``dv * dt`` to the skip's gradient already in ``dx``,
    takes ``ddt = sum(dv * x)`` with the gate's ``dg * A``, and writes the raw time step's gradient rounded as autograd
    rounds it through upstream's bf16 ops, with the block's share of the bias's and ``A_log``'s."""
    block = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1) * HEADS + tl.arange(0, HEADS)
    dim = tl.arange(0, HEAD_DIM)
    in_head = head < heads
    cells = head[:, None] * head_dim + dim[None, :]
    in_cell = in_head[:, None] & (dim[None, :] < head_dim)
    bias = tl.load(bias_ptr + head, mask=in_head, other=0.0).to(tl.float32)
    a = -tl.exp(tl.load(a_log_ptr + head, mask=in_head, other=0.0).to(tl.float32))
    dbias = tl.zeros((HEADS,), dtype=tl.float32)
    da = tl.zeros((HEADS,), dtype=tl.float32)
    for index in range(ROWS):
        token = block * ROWS + index
        if token < tokens:
            dv = tl.load(dv_ptr + token * heads * head_dim + cells, mask=in_cell, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + token * x_stride + cells, mask=in_cell, other=0.0).to(tl.float32)
            dt = tl.load(dt_ptr + token * heads + head, mask=in_head, other=0.0)
            p_dx = dx_ptr + token * dx_stride + cells
            dx = tl.load(p_dx, mask=in_cell, other=0.0).to(tl.float32) + dv * dt[:, None]
            tl.store(p_dx, dx.to(dx_ptr.dtype.element_ty), mask=in_cell)
            dg = tl.load(dg_ptr + token * heads + head, mask=in_head, other=0.0)
            da += dg * dt
            raw = tl.load(raw_ptr + token * raw_stride + head, mask=in_head, other=0.0)
            summed = (raw.to(tl.float32) + bias).to(raw.dtype).to(tl.float32)
            softplus = tl.where(summed > 20.0, summed, libdevice.log1p(tl.exp(summed))).to(raw.dtype).to(tl.float32)
            # dt reaches fp32 through a cast of the bf16 clamp, so its gradient rounds to bf16 there.
            ddt = (tl.sum(dv * x, axis=1) + dg * a).to(raw.dtype).to(tl.float32)
            ddt = tl.where((softplus >= low) & (softplus <= high), ddt, 0.0)
            draw = tl.where(summed > 20.0, ddt, ddt * tl.sigmoid(summed)).to(raw.dtype)
            tl.store(draw_ptr + token * draw_stride + head, draw, mask=in_head)
            dbias += draw.to(tl.float32)
    tl.store(dbias_ptr + block * partial_stride + head, dbias, mask=in_head)
    tl.store(da_log_ptr + block * partial_stride + head, da * a, mask=in_head)


def _flat(tensor: torch.Tensor) -> torch.Tensor:
    """``[tokens, features]`` over ``[batch, length, features]``, a view wherever the last dimension is dense."""
    rows = tensor.reshape(-1, tensor.shape[-1])
    return rows if rows.stride(1) == 1 else rows.contiguous()


class _MambaMixer(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, projected, conv_weight, conv_bias, dt_bias, A_log, D, weight, seq_idx, mask, shape, dt_limit,
        group_size, eps, cu_seqlens, cu_seqlens_cpu, conv_bwd, replay,
    ):  # fmt: skip
        heads, head_dim, groups, state = shape
        batch, length = projected.shape[:2]
        inner = heads * head_dim
        conv_dim = inner + 2 * groups * state
        project_rows = _flat(projected)
        tokens = project_rows.shape[0]
        gate_rows = project_rows[:, :inner]
        raw_rows = project_rows[:, inner + conv_dim :]
        if "y" in replay:
            rows = replay.pop("conv")
            dt, q, k, v_scan, g_scan, layout = replay.pop("scan")
            context = (g_scan, layout)
            o, rstd, y = replay.pop("o"), replay.pop("rstd"), replay.pop("y")
        else:
            rows, B, C = conv_forward(
                project_rows[:, inner : inner + conv_dim], conv_weight, conv_bias, seq_idx, mask, length, inner,
                groups * state,
            )  # fmt: skip
            dt = torch.empty(batch, length, heads, device=projected.device, dtype=torch.float32)
            g = torch.empty_like(dt)
            _time_step_fwd_kernel[(tokens,)](
                raw_rows, dt_bias, A_log, dt, g, raw_rows.stride(0), heads, float(dt_limit[0]), float(dt_limit[1]),
                HEADS=triton.next_power_of_2(heads),
            )  # fmt: skip
            x = rows.view(batch, length, heads, head_dim)
            B, C = B.view(batch, length, groups, state), C.view(batch, length, groups, state)
            v = scaled_value(x, dt, B.dtype)
            flat = (lambda tensor: tensor.flatten(0, 1)[None]) if cu_seqlens is not None else (lambda tensor: tensor)
            q, k, v_scan, g_scan = flat(C), flat(B), flat(v), flat(g)
            o, _, context = grouped_scan_forward(q, k, v_scan, g_scan, 1.0, None, False, cu_seqlens, cu_seqlens_cpu)
            o = o.reshape(tokens, inner)
            y = torch.empty(tokens, inner, device=projected.device, dtype=projected.dtype)
            rstd = torch.empty(tokens * (inner // group_size), device=projected.device, dtype=torch.float32)
            _skip_norm_fwd_kernel[(rstd.numel(),)](
                o, rows, D, gate_rows, weight, y, rstd, rows.stride(0), gate_rows.stride(0), inner, group_size,
                head_dim, eps, BLOCK=triton.next_power_of_2(group_size), num_warps=_NORM_FWD_WARPS,
            )  # fmt: skip
            replay.update(keep_conv=rows, keep_o=o, keep_rstd=rstd, keep_y=y, keep_scan=(dt, q, k, v_scan, *context))
        ctx.save_for_backward(
            projected, conv_weight, conv_bias, rows, dt_bias, A_log, dt, D, weight, q, k, v_scan, context[0], o, rstd,
            seq_idx, mask,
        )  # fmt: skip
        ctx.layout, ctx.shape, ctx.group_size, ctx.cu_seqlens = context[1], shape, group_size, cu_seqlens
        ctx.dt_limit, ctx.conv_bwd = dt_limit, conv_bwd
        return y.view(batch, length, inner)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        (
            projected, conv_weight, conv_bias, rows, dt_bias, A_log, dt, D, weight, q, k, v_scan, g_scan, o, rstd,
            seq_idx, mask,
        ) = ctx.saved_tensors  # fmt: skip
        heads, head_dim, groups, state = ctx.shape
        group_size, inner, tokens = ctx.group_size, heads * head_dim, rows.shape[0]
        conv_dim = inner + 2 * groups * state
        project_rows = _flat(projected)
        gate_rows, raw_rows = project_rows[:, :inner], project_rows[:, inner + conv_dim :]
        # One buffer for in_proj's output gradient: the gate's, the conv input's and the time step's columns.
        dprojected = torch.empty(projected.shape, device=projected.device, dtype=projected.dtype)
        dproject_rows = dprojected.view(tokens, -1)
        dconv = torch.empty(tokens, conv_dim, device=rows.device, dtype=rows.dtype)
        do = torch.empty_like(o)
        blocks = triton.cdiv(tokens, _ROWS_PER_PROGRAM)
        # Each block of rows' share of the norm weight's, D's, dt_bias's and A_log's gradients, summed at once.
        partials = torch.empty(blocks, inner + 3 * heads, device=rows.device, dtype=torch.float32)
        dweight, dd, dbias, da_log = partials.split([inner, heads, heads, heads], dim=1)
        _skip_norm_bwd_kernel[(blocks, inner // group_size)](
            dy.reshape(tokens, inner).contiguous(), o, rows, D, gate_rows, weight, rstd, do, dconv, dproject_rows,
            dweight, dd, tokens, rows.stride(0), dconv.stride(0), gate_rows.stride(0), dproject_rows.stride(0),
            partials.stride(0), inner, group_size, head_dim, ROWS=_ROWS_PER_PROGRAM,
            HEADS_PER_GROUP=group_size // head_dim, HEAD_DIM=head_dim,
        )  # fmt: skip
        # dk and dq straight into B's and C's columns of the conv's gradient.
        dqk_out = (dconv[:, inner + groups * state :], dconv[:, inner : inner + groups * state])
        _, _, dv, dg, _ = grouped_scan_backward(
            q, k, v_scan, 1.0, None, ctx.cu_seqlens, (g_scan, ctx.layout), do.view(v_scan.shape), None, dqk_out
        )
        _value_and_time_step_bwd_kernel[(blocks, triton.cdiv(heads, _HEADS_PER_PROGRAM))](
            dv, rows, dconv, raw_rows, dproject_rows[:, inner + conv_dim :], dt_bias, A_log, dt, dg.reshape(dt.shape),
            dbias, da_log, tokens, rows.stride(0), dconv.stride(0), raw_rows.stride(0), dproject_rows.stride(0),
            partials.stride(0), heads, head_dim, float(ctx.dt_limit[0]), float(ctx.dt_limit[1]),
            ROWS=_ROWS_PER_PROGRAM, HEADS=_HEADS_PER_PROGRAM, HEAD_DIM=triton.next_power_of_2(head_dim),
        )  # fmt: skip
        if mask is not None:
            dconv.mul_(mask.reshape(tokens, 1).to(dconv.dtype))
        batch, length = projected.shape[:2]
        _, dconv_weight, dconv_bias, _ = ctx.conv_bwd(
            projected[..., inner : inner + conv_dim].transpose(1, 2), conv_weight, conv_bias,
            dconv.view(batch, length, conv_dim).transpose(1, 2), seq_idx, None, None,
            dprojected[..., inner : inner + conv_dim].transpose(1, 2), False, True,
        )  # fmt: skip
        dweight, dd, dbias, da_log = partials.sum(0).split([inner, heads, heads, heads])
        return (
            dprojected,
            dconv_weight,
            dconv_bias,
            dbias.to(dt_bias.dtype),
            da_log.to(A_log.dtype),
            dd.to(D.dtype),
            dweight.to(weight.dtype),
            *([None] * 10),
        )


class _ReplayedLinear(torch.autograd.Function):
    """``F.linear(x, weight, bias)`` whose output the checkpoint's first pass already computed: forward hands that
    output back, backward takes the input and weight gradients from the recompute's own ``x`` and ``weight``."""

    @staticmethod
    def forward(ctx, x, weight, bias, replay):
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        return replay.pop("output")

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        rows = grad.reshape(-1, grad.shape[-1])
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            dx = grad @ weight
        if ctx.needs_input_grad[1]:
            dw = rows.t() @ x.reshape(-1, x.shape[-1])
        if ctx.has_bias and ctx.needs_input_grad[2]:
            db = rows.sum(0)
        return dx, dw, db, None


def replayed_linear(x: torch.Tensor, linear: torch.nn.Linear, replay: dict) -> torch.Tensor:
    """``linear(x)`` taken from ``replay["output"]``, which the call consumes, with the gradients ``linear`` gives."""
    return _ReplayedLinear.apply(x, linear.weight, linear.bias, replay)


def mamba_mixer(
    projected: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    dt_bias: torch.Tensor,
    A_log: torch.Tensor,
    D: torch.Tensor,
    weight: torch.Tensor,
    shape: tuple[int, int, int, int],
    dt_limit: tuple[float, float],
    group_size: int,
    eps: float,
    seq_idx: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
    replay: dict | None = None,
) -> torch.Tensor:
    """Nemotron-H's mixer between its projections: from in_proj's ``[batch, length, inner + conv_dim + heads]``
    output (gate, conv input, raw time step) to the ``[batch, length, inner]`` gated norm's output in the projection's
    dtype, with ``shape`` ``(heads, head_dim, groups, state)``. The conv is the depthwise causal conv with SiLU (its
    ``[conv_dim, width]`` weight), ``mask`` a ``[batch, length]`` padding mask applied to its output, ``seq_idx`` and
    ``cu_seqlens`` the packed documents. ``dt = clamp(softplus(raw + dt_bias), *dt_limit)``, the log gate
    ``-exp(A_log) * dt``. With ``replay`` holding ``conv``, ``o``, ``rstd``, ``y`` and ``scan`` from a checkpoint's
    first pass, the forward hands ``y`` back and launches nothing; otherwise it leaves its own under ``keep_`` names
    there. Needs the ``causal_conv1d`` package; raises without it."""
    heads, head_dim, groups, state = shape
    inner = heads * head_dim
    if projected.shape[-1] != 2 * inner + 2 * groups * state + heads or inner % group_size:
        raise ValueError(
            f"The fused mixer takes in_proj's {2 * inner + 2 * groups * state + heads} features, its gate split into "
            f"norm groups of {group_size}; got {tuple(projected.shape)}."
        )
    if group_size % head_dim or group_size & (group_size - 1) or head_dim & (head_dim - 1):
        raise ValueError(
            f"The fused mixer's norm groups hold whole heads, both a power of two in size; got groups of {group_size} "
            f"and heads of {head_dim}."
        )
    # Optional native extension, absent unless the image installs causal-conv1d.
    from causal_conv1d.cpp_functions import causal_conv1d_bwd_function  # noqa: PLC0415

    return _MambaMixer.apply(
        projected, conv_weight, conv_bias, dt_bias, A_log, D, weight, seq_idx, mask, shape, dt_limit, group_size, eps,
        cu_seqlens, cu_seqlens_cpu, causal_conv1d_bwd_function, {} if replay is None else replay,
    )  # fmt: skip
