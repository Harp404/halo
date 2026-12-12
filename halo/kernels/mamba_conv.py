"""Mamba's depthwise causal conv with SiLU over the rows of in_proj's output, forward, in Triton: it writes the value, B
and C channels into three dense buffers, so the scan's inputs are not copied out of one conv-width tensor. A window
stops at its row's start and, given ``seq_idx``, at its document's."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Rows, channels and warps of one program: on an H200 at Lightning's 8,192 tokens every tile from 8 to 64 rows and 32
# to 256 channels ran within 82-87 us, at memory speed, and this one fastest on packed documents.
_CONV_ROWS = 64
_CONV_CHANNELS = 64
_CONV_WARPS = 2


@triton.jit
def _window_source(t, pos, back: tl.constexpr, in_rows, seq_ptr, seq_t, HAS_SEQ: tl.constexpr):
    """Row ``t - back`` and whether it lies in row ``t``'s window: in its batch row and, given ``seq_idx``, its
    document."""
    src = t - back
    valid = in_rows & (pos >= back)
    if HAS_SEQ:
        valid = valid & (tl.load(seq_ptr + src, mask=valid, other=-1) == seq_t)
    return src, valid


@triton.jit
def _pre_activation(
    x_ptr, x_stride, w_ptr, b_ptr, seq_ptr, t, c, in_rows, in_channels, length,
    WIDTH: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_SEQ: tl.constexpr,
):  # fmt: skip
    """``bias + sum_j w[c, j] * x[t - WIDTH + 1 + j, c]`` in fp32, oldest tap first, over the window's rows."""
    pos = t % length
    seq_t = tl.load(seq_ptr + t, mask=in_rows, other=-2) if HAS_SEQ else 0
    if HAS_BIAS:
        acc = tl.load(b_ptr + c, mask=in_channels, other=0.0).to(tl.float32)[None, :] + tl.zeros_like(
            t[:, None] + c[None, :]
        ).to(tl.float32)
    else:
        acc = tl.zeros_like(t[:, None] + c[None, :]).to(tl.float32)
    for j in tl.static_range(WIDTH):
        src, valid = _window_source(t, pos, WIDTH - 1 - j, in_rows, seq_ptr, seq_t, HAS_SEQ)
        x = tl.load(
            x_ptr + src[:, None] * x_stride + c[None, :], mask=valid[:, None] & in_channels[None, :], other=0.0
        )
        w = tl.load(w_ptr + c * WIDTH + j, mask=in_channels, other=0.0).to(tl.float32)
        acc += x.to(tl.float32) * w[None, :]
    return acc


@triton.jit
def _conv_fwd_kernel(
    x_ptr, x_stride, w_ptr, b_ptr, seq_ptr, mask_ptr, value_ptr, b_out_ptr, c_out_ptr,
    tokens, length, inner, group_width, channels,
    WIDTH: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_SEQ: tl.constexpr, HAS_MASK: tl.constexpr,
    ROWS: tl.constexpr, CHANNELS: tl.constexpr,
):  # fmt: skip
    t = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.program_id(1) * CHANNELS + tl.arange(0, CHANNELS)
    in_rows, in_channels = t < tokens, c < channels
    pre = _pre_activation(
        x_ptr, x_stride, w_ptr, b_ptr, seq_ptr, t, c, in_rows, in_channels, length, WIDTH, HAS_BIAS, HAS_SEQ
    )
    out = pre / (1.0 + tl.exp(-pre))
    if HAS_MASK:
        out = out * tl.load(mask_ptr + t, mask=in_rows, other=0).to(tl.float32)[:, None]
    out = out.to(value_ptr.dtype.element_ty)
    m = in_rows[:, None] & in_channels[None, :]
    rows = t[:, None]
    tl.store(value_ptr + rows * inner + c[None, :], out, mask=m & (c < inner)[None, :])
    in_b = (c >= inner) & (c < inner + group_width)
    tl.store(b_out_ptr + rows * group_width + (c - inner)[None, :], out, mask=m & in_b[None, :])
    in_c = c >= inner + group_width
    tl.store(c_out_ptr + rows * group_width + (c - inner - group_width)[None, :], out, mask=m & in_c[None, :])


def _optional(tensor: torch.Tensor | None, stand_in: torch.Tensor) -> torch.Tensor:
    return stand_in if tensor is None else tensor.reshape(-1)


def conv_forward(
    x_rows: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    mask: torch.Tensor | None,
    length: int,
    inner: int,
    group_width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``silu(conv(x))`` (times ``mask`` where given) of the ``[tokens, channels]`` rows ``x_rows``, each batch row
    ``length`` of them, with the ``[channels, width]`` ``weight``: ``(value, B, C)``, dense ``[tokens, inner]``,
    ``[tokens, group_width]`` and ``[tokens, group_width]`` in ``x_rows``'s dtype."""
    tokens, channels = x_rows.shape
    value = torch.empty(tokens, inner, device=x_rows.device, dtype=x_rows.dtype)
    b, c = (torch.empty(tokens, group_width, device=x_rows.device, dtype=x_rows.dtype) for _ in range(2))
    grid = (triton.cdiv(tokens, _CONV_ROWS), triton.cdiv(channels, _CONV_CHANNELS))
    _conv_fwd_kernel[grid](
        x_rows, x_rows.stride(0), weight.contiguous(), _optional(bias, weight), _optional(seq_idx, value),
        _optional(mask, value), value, b, c, tokens, length, inner, group_width, channels,
        WIDTH=weight.shape[-1], HAS_BIAS=bias is not None, HAS_SEQ=seq_idx is not None, HAS_MASK=mask is not None,
        ROWS=_CONV_ROWS, CHANNELS=_CONV_CHANNELS, num_warps=_CONV_WARPS,
    )  # fmt: skip
    return value, b, c
