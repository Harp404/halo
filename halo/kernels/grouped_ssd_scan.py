"""Mamba-2's SSD scan with grouped keys: fla's scalar-gated chunked linear attention, whose value heads each read their
group's shared query and key rather than a per-head copy. fla's two state kernels and its query/key gradient, which
write per value head, are here adapted from ``chunk_fwd_kernel_h``, ``chunk_bwd_kernel_dh`` and
``chunk_bwd_kernel_dqkwg`` (fla, MIT, Songlin Yang, Yu Zhang, Zhiyuan Li), scalar gate only, states stored
``[value, key]`` per head as fla's ``state_v_first``; the query/key gradient runs on Hopper too (fla #640)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from fla.ops.common.chunk_o import chunk_bwd_dv, chunk_fwd_o
from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.op import unflatten_program_id
from torch.autograd.function import once_differentiable

# fla's chunk length for the scalar-gated scan.
_CHUNK = 64
_STATE_CONFIGS = [
    triton.Config({"BK": block_k, "BV": block_v}, num_warps=warps, num_stages=stages)
    for block_k in (32, 64)
    for block_v in (32, 64)
    for warps in (2, 4, 8)
    # Four stages ran the forward state kernel fastest at Lightning's shape on an H200 (186 against 193 us).
    for stages in (2, 3, 4)
]


@triton.jit
def _sequence(i_n, cu_seqlens, chunk_offsets, T, BT: tl.constexpr, IS_VARLEN: tl.constexpr):
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        T = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos = i_n * T
        boh = i_n * tl.cdiv(T, BT)
    return bos, T, boh


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(configs=_STATE_CONFIGS, key=["H", "HV", "K", "V", "BT"])
@triton.jit(do_not_specialize=["T"])
def _grouped_fwd_h_kernel(
    k,
    v,
    g,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """The state before each chunk of one value head: ``h <- h * 2^g_last + k^T (v * 2^(g_last - g))``."""
    i_k, i_v, i_nh = unflatten_program_id(tl.cdiv(K, BK), tl.cdiv(V, BV))
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    bos, T, boh = _sequence(i_n, cu_seqlens, chunk_offsets, T, BT, IS_VARLEN)
    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_state = (o_v[:, None] < V) & (o_k[None, :] < K)
    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
        b_h = tl.trans(tl.load(h0 + i_nh * K * V + o_v[:, None] * K + o_k[None, :], mask=m_state, other=0.0))
        b_h = b_h.to(tl.float32)
    for i_t in range(tl.cdiv(T, BT)):
        i_t = i_t.to(tl.int64)
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        p_h = h + ((boh + i_t) * HV + i_hv) * K * V + o_v[:, None] * K + o_k[None, :]
        tl.store(p_h, tl.trans(b_h).to(p_h.dtype.element_ty), mask=m_state)
        b_k = tl.load(
            k + (bos * H + i_h) * K + o_k[:, None] + o_t[None, :] * (H * K),
            mask=(o_k[:, None] < K) & m_t[None, :],
            other=0.0,
        )
        b_v = tl.load(
            v + (bos * HV + i_hv) * V + o_t[:, None] * (HV * V) + o_v[None, :],
            mask=m_t[:, None] & (o_v[None, :] < V),
            other=0.0,
        )
        last = tl.minimum((i_t + 1) * BT, T) - 1
        b_g_last = tl.load(g + (bos + last) * HV + i_hv)
        b_g = tl.load(g + (bos + o_t) * HV + i_hv, mask=m_t, other=0.0)
        b_h *= tl.exp2(b_g_last)
        b_v = (b_v * tl.exp2(b_g_last - b_g)[:, None]).to(b_v.dtype)
        b_h = tl.dot(b_k, b_v, b_h)
    if STORE_FINAL_STATE:
        p_ht = ht + i_nh * K * V + o_v[:, None] * K + o_k[None, :]
        tl.store(p_ht, tl.trans(b_h).to(p_ht.dtype.element_ty), mask=m_state)


@triton.heuristics(
    {
        "STORE_INITIAL_STATE_GRADIENT": lambda args: args["dh0"] is not None,
        "USE_FINAL_STATE_GRADIENT": lambda args: args["dht"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(configs=_STATE_CONFIGS, key=["H", "HV", "K", "V", "BT"])
@triton.jit(do_not_specialize=["T", "scale"])
def _grouped_bwd_dh_kernel(
    q,
    g,
    do,
    dh,
    dht,
    dh0,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STORE_INITIAL_STATE_GRADIENT: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """The state's gradient past each chunk of one value head, last chunk first:
    ``dh <- dh * 2^g_last + (q * scale * 2^g)^T do``."""
    i_k, i_v, i_nh = unflatten_program_id(tl.cdiv(K, BK), tl.cdiv(V, BV))
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    bos, T, boh = _sequence(i_n, cu_seqlens, chunk_offsets, T, BT, IS_VARLEN)
    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_state = (o_v[:, None] < V) & (o_k[None, :] < K)
    b_dh = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_FINAL_STATE_GRADIENT:
        b_dh += tl.trans(tl.load(dht + i_nh * K * V + o_v[:, None] * K + o_k[None, :], mask=m_state, other=0.0))
    for i_t in range(tl.cdiv(T, BT) - 1, -1, -1):
        i_t = i_t.to(tl.int64)
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        p_dh = dh + ((boh + i_t) * HV + i_hv) * K * V + o_v[:, None] * K + o_k[None, :]
        tl.store(p_dh, tl.trans(b_dh).to(p_dh.dtype.element_ty), mask=m_state)
        b_q = tl.load(
            q + (bos * H + i_h) * K + o_k[:, None] + o_t[None, :] * (H * K),
            mask=(o_k[:, None] < K) & m_t[None, :],
            other=0.0,
        )
        b_do = tl.load(
            do + (bos * HV + i_hv) * V + o_t[:, None] * (HV * V) + o_v[None, :],
            mask=m_t[:, None] & (o_v[None, :] < V),
            other=0.0,
        )
        last = tl.minimum((i_t + 1) * BT, T) - 1
        b_g = tl.load(g + (bos + o_t) * HV + i_hv, mask=m_t, other=0.0)
        b_q = (b_q * scale * tl.exp2(b_g)[None, :]).to(b_q.dtype)
        b_dh *= tl.exp2(tl.load(g + (bos + last) * HV + i_hv))
        b_dh = tl.dot(b_q, b_do.to(b_q.dtype), b_dh)
    if STORE_INITIAL_STATE_GRADIENT:
        p_dh0 = dh0 + i_nh * K * V + o_v[:, None] * K + o_k[None, :]
        tl.store(p_dh0, tl.trans(b_dh).to(p_dh0.dtype.element_ty), mask=m_state)


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.autotune(
    configs=[
        triton.Config({"BK": block_k}, num_warps=warps, num_stages=stages)
        for block_k in (32, 64)
        for warps in (4, 8)
        for stages in (2, 3)
    ],
    key=["H", "HV", "K", "V", "BT"],
    # A trial at another block width leaves partial sums in slots the chosen width never writes.
    reset_to_zero=["dg"],
)
@triton.jit(do_not_specialize=["T"])
def _grouped_bwd_dqkwg_kernel(
    q,
    k,
    v,
    g,
    h,
    do,
    dh,
    dq,
    dk,
    dg,
    cu_seqlens,
    chunk_indices,
    scale,
    out_stride,
    B,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """One key head's ``dq`` and ``dk`` over its group's value heads, each head's term rounded to the input dtype as
    fla's per-head store rounds it, and each value head's ``dg``."""
    i_k, i_t = unflatten_program_id(tl.cdiv(K, BK))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    all = (B * T).to(tl.int64)
    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        T = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    else:
        i_tg = i_b * tl.cdiv(T, BT) + i_t
        bos = i_b * T
    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_k = i_k * BK + tl.arange(0, BK)
    m_qk = m_t[:, None] & (o_k < K)[None, :]
    m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t)
    b_q = tl.load(q + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0)
    b_k = tl.load(k + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0)
    last = tl.minimum(i_t * BT + BT, T) - 1
    b_dq_group = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk_group = tl.zeros([BT, BK], dtype=tl.float32)
    for i_g in range(HV // H):
        i_hv = i_h * (HV // H) + i_g
        b_dq = tl.zeros([BT, BK], dtype=tl.float32)
        b_dk = tl.zeros([BT, BK], dtype=tl.float32)
        b_ds = tl.zeros([BT, BT], dtype=tl.float32)
        b_dg_last = tl.zeros([1], dtype=tl.float32)
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_tv = m_t[:, None] & (o_v < V)[None, :]
            m_h = (o_v < V)[:, None] & (o_k < K)[None, :]
            p_tv = (bos * HV + i_hv) * V + o_t[:, None] * (HV * V) + o_v[None, :]
            p_state = (i_tg * HV + i_hv) * K * V + o_v[:, None] * K + o_k[None, :]
            b_v = tl.load(v + p_tv, mask=m_tv, other=0.0)
            b_do = tl.load(do + p_tv, mask=m_tv, other=0.0)
            b_h = tl.load(h + p_state, mask=m_h, other=0.0)
            b_dh = tl.load(dh + p_state, mask=m_h, other=0.0)
            b_dg_last += tl.sum(b_h * b_dh)
            b_ds = tl.dot(b_do, tl.trans(b_v), b_ds)
            b_dq = tl.dot(b_do, b_h.to(b_do.dtype), b_dq)
            b_dk = tl.dot(b_v, b_dh.to(b_v.dtype), b_dk)
        b_g = tl.load(g + (bos + o_t) * HV + i_hv, mask=m_t, other=0.0)
        b_g_last = tl.load(g + (bos + last) * HV + i_hv)
        b_dg_last *= tl.exp2(b_g_last)
        b_dq = b_dq * tl.exp2(b_g)[:, None] * scale
        b_dk = b_dk * tl.where(m_t, tl.exp2(-b_g + b_g_last), 0)[:, None]
        b_dg_last += tl.sum(b_dk * b_k)
        b_ds = tl.where(m_A, b_ds * tl.exp2(b_g[:, None] - b_g[None, :]), 0) * scale
        b_ds = b_ds.to(b_k.dtype)
        b_dq = tl.dot(b_ds, b_k, b_dq)
        b_dk = tl.dot(tl.trans(b_ds), b_q, b_dk)
        b_dg = tl.sum(b_dq * b_q, axis=1) - tl.sum(b_dk * b_k, axis=1)
        b_dg = tl.where(o_t < last, b_dg, b_dg + b_dg_last)
        tl.store(dg + i_k * all * HV + (bos + o_t) * HV + i_hv, b_dg, mask=m_t)
        b_dq_group += b_dq.to(dq.dtype.element_ty).to(tl.float32)
        b_dk_group += b_dk.to(dk.dtype.element_ty).to(tl.float32)
    p_out = (bos + o_t[:, None]) * out_stride + i_h * K + o_k[None, :]
    tl.store(dq + p_out, b_dq_group.to(dq.dtype.element_ty), mask=m_qk)
    tl.store(dk + p_out, b_dk_group.to(dk.dtype.element_ty), mask=m_qk)


def _grouped_dqkwg(q, k, v, do, h, dh, g, scale, cu_seqlens, chunks, chunk_indices, out=None):
    """``(dq, dk, dg)``; ``out``, ``[tokens, key heads * K]`` row views sharing one row stride, takes dq and dk."""
    batch, length, key_heads, K = q.shape
    value_heads, V = v.shape[2:]
    dq, dk = (torch.empty_like(q), torch.empty_like(k)) if out is None else out
    out_stride = key_heads * K if out is None else dq.stride(0)
    # Room for the narrowest block the autotuner may pick; the unused partials stay zero.
    dg = torch.zeros(triton.cdiv(K, 32), batch, length, value_heads, device=g.device, dtype=torch.float32)

    # A row's chunks along the first axis, its batch row along the second; packed rows come as one batch row.
    row_chunks = chunks // batch

    def grid(meta):
        return (triton.cdiv(K, meta["BK"]) * row_chunks, batch * key_heads)

    _grouped_bwd_dqkwg_kernel[grid](
        q, k, v, g, h, do, dh, dq, dk, dg, cu_seqlens, chunk_indices, scale, out_stride, batch, length,
        H=key_heads, HV=value_heads, K=K, V=V, BT=_CHUNK, BV=min(triton.next_power_of_2(V), 64),
    )  # fmt: skip
    return dq, dk, dg.sum(0)


def _bounds(cu_seqlens, cu_seqlens_cpu, batch: int, length: int):
    """(sequences, chunks, chunk offsets, chunk indices) for fla's kernels."""
    if cu_seqlens is None:
        return batch, batch * triton.cdiv(length, _CHUNK), None, None
    chunk_offsets = prepare_chunk_offsets(cu_seqlens, _CHUNK)
    chunk_indices = prepare_chunk_indices(cu_seqlens, _CHUNK, cu_seqlens_cpu=cu_seqlens_cpu)
    return len(cu_seqlens) - 1, len(chunk_indices), chunk_offsets, chunk_indices


def _state_grid(K: int, V: int, sequences: int, heads: int):
    return lambda meta: (triton.cdiv(K, meta["BK"]) * triton.cdiv(V, meta["BV"]) * sequences * heads,)


def _forward_states(k, v, g, h0, output_final_state, cu_seqlens, layout, dtype):
    batch, length, key_heads, K = k.shape
    value_heads, V = v.shape[2:]
    sequences, chunks, chunk_offsets, _ = layout
    rows = 1 if cu_seqlens is not None else batch
    h = k.new_empty(rows, chunks // rows, value_heads, V, K, dtype=dtype)
    ht = k.new_empty(sequences, value_heads, V, K, dtype=torch.float32) if output_final_state else None
    _grouped_fwd_h_kernel[_state_grid(K, V, sequences, value_heads)](
        k, v, g, h, h0, ht, cu_seqlens, chunk_offsets, length, H=key_heads, HV=value_heads, K=K, V=V, BT=_CHUNK
    )
    return h, ht


def grouped_scan_context(g, cu_seqlens, cu_seqlens_cpu):
    """What :func:`grouped_scan_backward` reads besides the inputs: the chunk-summed gate and the sequence layout."""
    layout = _bounds(cu_seqlens, cu_seqlens_cpu, g.shape[0], g.shape[1])
    g = chunk_local_cumsum(g, chunk_size=_CHUNK, scale=RCP_LN2, cu_seqlens=cu_seqlens, chunk_indices=layout[3])
    return g, layout


def grouped_scan_forward(q, k, v, g, scale, initial_state, output_final_state, cu_seqlens, cu_seqlens_cpu):
    """``(o, final state, backward context)`` on contiguous inputs, the context as :func:`grouped_scan_context`."""
    g, layout = grouped_scan_context(g, cu_seqlens, cu_seqlens_cpu)
    chunk_indices = layout[3]
    h, final_state = _forward_states(k, v, g, initial_state, output_final_state, cu_seqlens, layout, k.dtype)
    o = chunk_fwd_o(q, k, v, h, g=g, scale=scale, state_v_first=True, cu_seqlens=cu_seqlens,
                    chunk_size=_CHUNK, chunk_indices=chunk_indices)  # fmt: skip
    return o.to(q.dtype), final_state, (g, layout)


def grouped_scan_backward(q, k, v, scale, initial_state, cu_seqlens, context, do, dht, dqk_out=None):
    """``(dq, dk, dv, dg, dh0)`` for the raw gate, from :func:`grouped_scan_forward`'s context; ``dqk_out``, two
    ``[tokens, key heads * K]`` row views of one buffer, takes dq and dk in place of their own tensors."""
    g, layout = context
    sequences, _, chunk_offsets, chunk_indices = layout
    K, V, key_heads, value_heads = q.shape[-1], v.shape[-1], q.shape[2], v.shape[2]
    do = do.contiguous()
    # In the input's dtype, as every kernel reading the states casts them to it before its dots: fp32 states only
    # doubled their traffic, moving no gradient but the gate's, by about 1e-6.
    h, _ = _forward_states(k, v, g, initial_state, False, cu_seqlens, layout, k.dtype)
    dh = torch.empty_like(h)
    dh0 = torch.empty_like(initial_state, dtype=torch.float32) if initial_state is not None else None
    _grouped_bwd_dh_kernel[_state_grid(K, V, sequences, value_heads)](
        q, g, do, dh, dht, dh0, cu_seqlens, chunk_offsets, scale, q.shape[1],
        H=key_heads, HV=value_heads, K=K, V=V, BT=_CHUNK,
    )  # fmt: skip
    bounds = {"state_v_first": True, "cu_seqlens": cu_seqlens, "chunk_size": _CHUNK, "chunk_indices": chunk_indices}
    dq, dk, dg = _grouped_dqkwg(q, k, v, do, h, dh, g, scale, cu_seqlens, layout[1], chunk_indices, dqk_out)
    dv = chunk_bwd_dv(q, k, do, dh, g=g, scale=scale, **bounds)
    dg = chunk_local_cumsum(dg, chunk_size=_CHUNK, reverse=True, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
    return dq, dk, dv, dg, dh0


class _GroupedChunkScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, scale, initial_state, output_final_state, cu_seqlens, cu_seqlens_cpu):
        o, final_state, context = grouped_scan_forward(
            q, k, v, g, scale, initial_state, output_final_state, cu_seqlens, cu_seqlens_cpu
        )
        ctx.save_for_backward(q, k, v, context[0], initial_state)
        ctx.scale, ctx.cu_seqlens, ctx.layout = scale, cu_seqlens, context[1]
        return o, final_state

    @staticmethod
    @once_differentiable
    def backward(ctx, do, dht):
        q, k, v, g, initial_state = ctx.saved_tensors
        dq, dk, dv, dg, dh0 = grouped_scan_backward(
            q, k, v, ctx.scale, initial_state, ctx.cu_seqlens, (g, ctx.layout), do, dht
        )
        return dq.to(q), dk.to(k), dv.to(v), dg.to(g), None, dh0, None, None, None


def grouped_chunk_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """fla's ``chunk_simple_gla`` with ``state_v_first`` for ``[B, T, H, K]`` ``q`` and ``k`` shared by groups of the
    ``HV`` value heads of ``[B, T, HV, V]`` ``v`` and ``[B, T, HV]`` log gate ``g``; ``B`` is 1 with ``cu_seqlens``.
    Returns the ``[B, T, HV, V]`` output and, if asked, the fp32 ``[N, HV, V, K]`` state past each sequence."""
    if v.shape[2] % q.shape[2] or k.shape != q.shape or g.shape != v.shape[:3]:
        raise ValueError(
            f"The grouped scan takes q and k of one [B, T, H, K] shape whose H divides v's heads, and a gate of v's "
            f"[B, T, HV]; got q {tuple(q.shape)}, k {tuple(k.shape)}, v {tuple(v.shape)}, g {tuple(g.shape)}."
        )
    if cu_seqlens is not None and q.shape[0] != 1:
        raise ValueError(f"Variable-length rows come flattened into one batch row; got {q.shape[0]}.")
    q, k, v, g = (tensor.contiguous() for tensor in (q, k, v, g))
    return _GroupedChunkScan.apply(q, k, v, g, scale, initial_state, output_final_state, cu_seqlens, cu_seqlens_cpu)
