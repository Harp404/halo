"""Nemotron-H's Mamba mixer from its conv output to its gated norm as one autograd function: the value ``x·dt``, the
grouped SSD scan, then ``weight * norm_per_group((y + D·x) * silu(gate))`` in one kernel, stored in the projection's
dtype. Backward inverts the norm and the skip in one kernel and writes the conv output's gradient, ``x``, ``B`` and
``C`` alike, into one buffer, so no split concatenates it back. One program reduces one norm group of one row, so a
run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

from halo.kernels.grouped_ssd_scan import grouped_scan_backward, grouped_scan_forward
from halo.kernels.mamba_ssd import scaled_value

# Rows one backward program takes: its share of the norm weight's and D's gradients is one fp32 row of partial sums.
_ROWS_PER_PROGRAM = 64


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
    features,
    group_size,
    head_dim,
    heads,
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
            tl.store(dgate_ptr + row * features + cols, dgate.to(dgate_ptr.dtype.element_ty))
            tl.store(do_ptr + row * features + cols, dsummed.to(do_ptr.dtype.element_ty))
            tl.store(dx_ptr + row * dx_stride + cols, (dsummed * d).to(dx_ptr.dtype.element_ty))
            dd += tl.sum(tl.reshape(dsummed * x, (HEADS_PER_GROUP, HEAD_DIM)), axis=1)
    tl.store(dweight_ptr + block * features + cols, dweight)
    tl.store(dd_ptr + block * heads + group * HEADS_PER_GROUP + tl.arange(0, HEADS_PER_GROUP), dd)


@triton.jit
def _value_bwd_accumulate_kernel(
    dv_ptr,
    x_ptr,
    dt_ptr,
    dx_ptr,
    ddt_ptr,
    x_stride,
    dx_stride,
    heads,
    head_dim,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Adds ``dv * dt`` to the skip's gradient already in ``dx`` and writes ``ddt = sum(dv * x)``."""
    token = tl.program_id(0).to(tl.int64)
    head = tl.arange(0, HEADS)
    dim = tl.arange(0, HEAD_DIM)
    cells = head[:, None] * head_dim + dim[None, :]
    in_cell = (head[:, None] < heads) & (dim[None, :] < head_dim)
    dv = tl.load(dv_ptr + token * heads * head_dim + cells, mask=in_cell, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + token * x_stride + cells, mask=in_cell, other=0.0).to(tl.float32)
    dt = tl.load(dt_ptr + token * heads + head, mask=head < heads, other=0.0)
    dx = tl.load(dx_ptr + token * dx_stride + cells, mask=in_cell, other=0.0).to(tl.float32) + dv * dt[:, None]
    tl.store(dx_ptr + token * dx_stride + cells, dx.to(dx_ptr.dtype.element_ty), mask=in_cell)
    tl.store(ddt_ptr + token * heads + head, tl.sum(dv * x, axis=1), mask=head < heads)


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
def _time_step_bwd_kernel(
    raw_ptr,
    bias_ptr,
    a_log_ptr,
    dt_ptr,
    ddt_ptr,
    dg_ptr,
    draw_ptr,
    dbias_ptr,
    da_log_ptr,
    tokens,
    raw_stride,
    heads,
    low,
    high,
    ROWS: tl.constexpr,
    HEADS: tl.constexpr,
):
    """The raw time step's gradient, rounded as autograd rounds it through upstream's bf16 ops, and one block of rows'
    share of the bias's and ``A_log``'s."""
    block = tl.program_id(0).to(tl.int64)
    head = tl.arange(0, HEADS)
    in_head = head < heads
    bias = tl.load(bias_ptr + head, mask=in_head, other=0.0).to(tl.float32)
    a = -tl.exp(tl.load(a_log_ptr + head, mask=in_head, other=0.0).to(tl.float32))
    dbias = tl.zeros((HEADS,), dtype=tl.float32)
    da = tl.zeros((HEADS,), dtype=tl.float32)
    for index in range(ROWS):
        token = block * ROWS + index
        if token < tokens:
            raw = tl.load(raw_ptr + token * raw_stride + head, mask=in_head, other=0.0)
            summed = (raw.to(tl.float32) + bias).to(raw.dtype).to(tl.float32)
            softplus = tl.where(summed > 20.0, summed, libdevice.log1p(tl.exp(summed))).to(raw.dtype).to(tl.float32)
            dt = tl.load(dt_ptr + token * heads + head, mask=in_head, other=0.0)
            dg = tl.load(dg_ptr + token * heads + head, mask=in_head, other=0.0)
            da += dg * dt
            # dt reaches fp32 through a cast of the bf16 clamp, so its gradient rounds to bf16 there.
            ddt = (tl.load(ddt_ptr + token * heads + head, mask=in_head, other=0.0) + dg * a).to(raw.dtype)
            ddt = tl.where((softplus >= low) & (softplus <= high), ddt.to(tl.float32), 0.0)
            draw = tl.where(summed > 20.0, ddt, ddt * tl.sigmoid(summed)).to(raw.dtype)
            tl.store(draw_ptr + token * heads + head, draw, mask=in_head)
            dbias += draw.to(tl.float32)
    tl.store(dbias_ptr + block * heads + head, dbias, mask=in_head)
    tl.store(da_log_ptr + block * heads + head, da * a, mask=in_head)


def _flat(tensor: torch.Tensor) -> torch.Tensor:
    """``[tokens, features]`` over ``[batch, length, features]``, a view wherever the last dimension is dense."""
    rows = tensor.reshape(-1, tensor.shape[-1])
    return rows if rows.stride(1) == 1 else rows.contiguous()


class _MambaScanNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, conv, raw_dt, dt_bias, A_log, D, gate, weight, shape, dt_limit, group_size, eps, cu_seqlens,
        cu_seqlens_cpu, out_dtype, replay,
    ):  # fmt: skip
        heads, head_dim, groups, state = shape
        batch, length = conv.shape[:2]
        inner = heads * head_dim
        rows, gate_rows, raw_rows = _flat(conv), _flat(gate), _flat(raw_dt)
        tokens = rows.shape[0]
        if "y" in replay:
            dt, q, k, v_scan, g_scan, layout = replay.pop("scan")
            context = (g_scan, layout)
            o, rstd, y = replay.pop("o"), replay.pop("rstd"), replay.pop("y")
        else:
            dt = torch.empty(batch, length, heads, device=conv.device, dtype=torch.float32)
            g = torch.empty_like(dt)
            _time_step_fwd_kernel[(tokens,)](
                raw_rows, dt_bias, A_log, dt, g, raw_rows.stride(0), heads, float(dt_limit[0]), float(dt_limit[1]),
                HEADS=triton.next_power_of_2(heads),
            )  # fmt: skip
            x = rows[:, :inner].view(batch, length, heads, head_dim)
            B = rows[:, inner : inner + groups * state].reshape(batch, length, groups, state).contiguous()
            C = rows[:, inner + groups * state :].reshape(batch, length, groups, state).contiguous()
            v = scaled_value(x, dt, B.dtype)
            flat = (lambda tensor: tensor.flatten(0, 1)[None]) if cu_seqlens is not None else (lambda tensor: tensor)
            q, k, v_scan, g_scan = flat(C), flat(B), flat(v), flat(g)
            o, _, context = grouped_scan_forward(q, k, v_scan, g_scan, 1.0, None, False, cu_seqlens, cu_seqlens_cpu)
            o = o.reshape(tokens, inner)
            y = torch.empty(tokens, inner, device=conv.device, dtype=out_dtype)
            rstd = torch.empty(tokens * (inner // group_size), device=conv.device, dtype=torch.float32)
            _skip_norm_fwd_kernel[(rstd.numel(),)](
                o, rows, D, gate_rows, weight, y, rstd, rows.stride(0), gate_rows.stride(0), inner, group_size,
                head_dim, eps, BLOCK=triton.next_power_of_2(group_size),
            )  # fmt: skip
            replay.update(keep_o=o, keep_rstd=rstd, keep_y=y, keep_scan=(dt, q, k, v_scan, *context))
        ctx.save_for_backward(
            rows, gate_rows, raw_rows, dt_bias, A_log, dt, D, weight, q, k, v_scan, context[0], o, rstd
        )
        ctx.layout, ctx.shape, ctx.group_size, ctx.cu_seqlens = context[1], shape, group_size, cu_seqlens
        ctx.conv_shape, ctx.gate_shape, ctx.raw_shape, ctx.dt_limit = conv.shape, gate.shape, raw_dt.shape, dt_limit
        return y.view(batch, length, inner)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        rows, gate_rows, raw_rows, dt_bias, A_log, dt, D, weight, q, k, v_scan, g_scan, o, rstd = ctx.saved_tensors
        heads, head_dim, groups, state = ctx.shape
        group_size, inner, tokens = ctx.group_size, heads * head_dim, rows.shape[0]
        dconv = torch.empty(tokens, rows.shape[1], device=rows.device, dtype=rows.dtype)
        dgate = torch.empty(gate_rows.shape, device=rows.device, dtype=gate_rows.dtype)
        do = torch.empty_like(o)
        blocks = triton.cdiv(tokens, _ROWS_PER_PROGRAM)
        dweight = torch.empty(blocks, inner, device=rows.device, dtype=torch.float32)
        dd = torch.empty(blocks, heads, device=rows.device, dtype=torch.float32)
        _skip_norm_bwd_kernel[(blocks, inner // group_size)](
            dy.reshape(tokens, inner).contiguous(), o, rows, D, gate_rows, weight, rstd, do, dconv, dgate, dweight, dd,
            tokens, rows.stride(0), dconv.stride(0), gate_rows.stride(0), inner, group_size, head_dim, heads,
            ROWS=_ROWS_PER_PROGRAM, HEADS_PER_GROUP=group_size // head_dim, HEAD_DIM=head_dim,
        )  # fmt: skip
        dq, dk, dv, dg, _ = grouped_scan_backward(
            q, k, v_scan, 1.0, None, ctx.cu_seqlens, (g_scan, ctx.layout), do.view(v_scan.shape), None
        )
        ddt = torch.empty(dt.shape, device=dt.device, dtype=torch.float32)
        _value_bwd_accumulate_kernel[(tokens,)](
            dv, rows, dt, dconv, ddt, rows.stride(0), dconv.stride(0), heads, head_dim,
            HEADS=triton.next_power_of_2(heads), HEAD_DIM=triton.next_power_of_2(head_dim),
        )  # fmt: skip
        dconv[:, inner : inner + groups * state] = dk.reshape(tokens, groups * state)
        dconv[:, inner + groups * state :] = dq.reshape(tokens, groups * state)
        draw = torch.empty(tokens, heads, device=rows.device, dtype=raw_rows.dtype)
        dbias = torch.empty(blocks, heads, device=rows.device, dtype=torch.float32)
        da_log = torch.empty(blocks, heads, device=rows.device, dtype=torch.float32)
        _time_step_bwd_kernel[(blocks,)](
            raw_rows, dt_bias, A_log, dt, ddt, dg.reshape(dt.shape), draw, dbias, da_log, tokens, raw_rows.stride(0),
            heads, float(ctx.dt_limit[0]), float(ctx.dt_limit[1]), ROWS=_ROWS_PER_PROGRAM,
            HEADS=triton.next_power_of_2(heads),
        )  # fmt: skip
        return (
            dconv.view(ctx.conv_shape),
            draw.view(ctx.raw_shape),
            dbias.sum(0).to(dt_bias.dtype),
            da_log.sum(0).to(A_log.dtype),
            dd.sum(0).to(D.dtype),
            dgate.view(ctx.gate_shape),
            dweight.sum(0).to(weight.dtype),
            *([None] * 8),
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


def mamba_scan_norm(
    conv: torch.Tensor,
    raw_dt: torch.Tensor,
    dt_bias: torch.Tensor,
    A_log: torch.Tensor,
    D: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    shape: tuple[int, int, int, int],
    dt_limit: tuple[float, float],
    group_size: int,
    eps: float,
    out_dtype: torch.dtype,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
    replay: dict | None = None,
) -> torch.Tensor:
    """With ``replay`` holding ``o``, ``rstd``, ``y`` and ``scan`` from a checkpoint's first pass, the forward hands
    ``y`` back and launches nothing; otherwise it leaves its own as ``keep_o``, ``keep_rstd``, ``keep_y`` and
    ``keep_scan`` there.
    The mixer's ``[batch, length, heads * head_dim]`` normed scan output in ``out_dtype``, for the conv output
    ``[batch, length, heads * head_dim + 2 * groups * state]`` (x, B, C), the projection's raw time step ``[batch,
    length, heads]`` with its bias and ``A_log`` (``dt = clamp(softplus(raw + bias), *dt_limit)``, log gate
    ``-exp(A_log) * dt``), per-head ``D``, the ``[batch, length, heads * head_dim]`` norm gate and its weight; ``shape``
    is ``(heads, head_dim, groups, state)``. Packed documents pass their bounds over the flattened rows."""
    heads, head_dim, groups, state = shape
    inner = heads * head_dim
    if conv.shape[-1] != inner + 2 * groups * state or gate.shape[-1] != inner or inner % group_size:
        raise ValueError(
            f"The fused scan takes a conv output of {inner + 2 * groups * state} features and a gate of {inner} split "
            f"into norm groups of {group_size}; got {tuple(conv.shape)} and {tuple(gate.shape)}."
        )
    if group_size % head_dim or group_size & (group_size - 1) or head_dim & (head_dim - 1):
        raise ValueError(
            f"The fused scan's norm groups hold whole heads, both a power of two in size; got groups of {group_size} "
            f"and heads of {head_dim}."
        )
    return _MambaScanNorm.apply(
        conv, raw_dt, dt_bias, A_log, D, gate, weight, shape, dt_limit, group_size, eps, cu_seqlens, cu_seqlens_cpu,
        out_dtype, {} if replay is None else replay,
    )  # fmt: skip
