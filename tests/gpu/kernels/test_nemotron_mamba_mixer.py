#!/usr/bin/env python
"""Nemotron-H's Mamba block at the release's shape on Halo's conv kernels and fla's scan, whose packed path and
recompute only run here: documents equal themselves alone, each GC mode equals no GC, the grouped body equals
upstream's, fla's scan equals it to bf16 operands, the grouped scan equals fla's on per-head copies, the conv, gated
norm and SSD kernels equal their eager forms, and the recompute stays under its per-token memory bar."""

import copy
import functools
import statistics
import sys
import time

import torch
import torch.nn.functional as F
import triton
from causal_conv1d import causal_conv1d_fn
from fla.ops.common import chunk_o as fla_chunk_o
from fla.ops.simple_gla import chunk_simple_gla
from peft import LoraConfig, inject_adapter_in_model
from torch.utils.checkpoint import checkpoint
from transformers import NemotronHConfig
from transformers.activations import ReLUSquaredActivation
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels import fla_launch, grouped_ssd_scan
from halo.kernels.gated_delta_backward import (
    chunk_bwd_dqkwg_torch,
    register_torch_gated_backward,
    uses_torch_gated_backward,
)
from halo.kernels.grouped_ssd_scan import grouped_chunk_scan
from halo.kernels.mamba_conv import conv_forward
from halo.kernels.mamba_ssd import scaled_value, ssd_skip
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import NEMOTRON_H_RELEASE_TEXT_CONFIG
from tests.common.nemotron_h import tiny_lightning_config
from tests.common.numerics import fro_rel_err, max_abs_rel_err
from tests.common.rank_log import log

_LAYER = 0
_SEED = 1234
_DOCUMENTS = {
    "even": (512,) * 16,
    "skewed": (4096, 2048, 1024, 512, 256, 128, 64, 64),
    "short": (128,) * 64,
}
_ROW_TOKENS = 8192
_LONG_ROW_TOKENS = 32768
# Stock init hides a crossed boundary below rounding.
_IN_PROJ_SCALE = 50.0
# bf16 at the block's output, a document against itself alone.
_ISOLATED = 2e-2
_CROSSED = 1e-1
_FP32_SCAN = 1e-5
# fla's bf16 operands against upstream's fp32 scan, output and every gradient; measured at most 4.3e-3.
_FLA_SCAN = 1e-2
# The gate's gradient sums over key blocks in another order and reads bf16 states where fla reads fp32 ones
# (measured 1.0e-6 at 8,192 tokens).
_GATE_GRADIENT_ORDER = 5e-6
# The grouped query/key gradient kernel against Halo's torch form, which sums in another order (measured at most 3.8e-5
# on H200); a miscompile like fla #640's moves dk and dg by order one.
_GROUPED_DQKWG = 2e-4
# The fused mixer against upstream's forward on the scan patch and gated norm kernel, gradients rounding to bf16 once
# where that path rounds twice (measured at most 1.7e-3).
_FUSED_MIXER = 5e-3
# The conv's weight gradient sums in a nondeterministic order (measured 5e-5 between identical runs).
_CONV_WEIGHT_RUN_TO_RUN = 1e-3
# The gated norm's kernel against upstream's eager form on the scan's fp32 output: fp32 against fp32, summed apart;
# the bf16 gate gradient flips an occasional rounding on those last bits (measured 1.5e-5).
_GATED_NORM = 1e-5
_GATED_NORM_BF16 = 1e-4
_GC_GRAD_REL = 5e-3
# Peak net of the block's gradients, reentrant recompute, with the per-group scan.
_RECOMPUTE_MB_PER_TOKEN = 0.85
_TIMED_PASSES = 5


def _block(device: torch.device) -> nemotron_modeling.NemotronHBlock:
    torch.manual_seed(_SEED)
    config = NemotronHConfig(**NEMOTRON_H_RELEASE_TEXT_CONFIG)
    config._attn_implementation = "sdpa"
    block = nemotron_modeling.NemotronHBlock(config, layer_idx=_LAYER)
    assert isinstance(block.mixer, nemotron_modeling.NemotronHMamba2Mixer), "the release's layer 0 is Mamba"
    with torch.no_grad():
        block.mixer.in_proj.weight.mul_(_IN_PROJ_SCALE)
    return block.to(device=device, dtype=torch.bfloat16).train()


def _hidden(tokens: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(_SEED)
    hidden_size = NEMOTRON_H_RELEASE_TEXT_CONFIG["hidden_size"]
    return torch.randn(1, tokens, hidden_size, generator=generator, device=device, dtype=torch.bfloat16)


def _seq_idx(lengths: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return (
        torch.cat([torch.full((length,), index, device=device) for index, length in enumerate(lengths)])
        .int()
        .unsqueeze(0)
    )


def _spans(lengths: tuple[int, ...]) -> list[tuple[int, int]]:
    edges = torch.tensor([0, *lengths]).cumsum(0).tolist()
    return list(zip(edges[:-1], edges[1:], strict=True))


def test_the_conv_kernel_runs(device: torch.device) -> None:
    """The stack's proof of what it measured: inside the fused mixer the forward launches Halo's conv kernel and the
    backward causal-conv1d's, and no cuDNN convolution runs."""
    block = _block(device)
    hidden = _hidden(2048, device).requires_grad_(True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
        block(hidden).float().pow(2).sum().backward()
        torch.cuda.synchronize(device)
    kernels = {event.key for event in profile.key_averages()}
    assert "_conv_fwd_kernel" in kernels, sorted(kernels)
    assert not any("causal_conv1d" in name and "fwd" in name for name in kernels), sorted(kernels)
    assert any("causal_conv1d" in name and "bwd" in name for name in kernels), sorted(kernels)
    assert not any("cudnn" in name.lower() or "convolution" in name.lower() for name in kernels), sorted(kernels)


def _conv_reference(x, weight, bias, seq_idx, mask, length):
    """The causal depthwise conv with SiLU in eager ops, each tap zeroed where it reaches past its row's start or
    into an earlier document, the output times the padding mask."""
    width, positions = weight.shape[1], torch.arange(x.shape[0], device=x.device) % length
    pre = bias.expand_as(x)
    for tap in range(width):
        back = width - 1 - tap
        shifted = F.pad(x, (0, 0, back, 0))[: x.shape[0]]
        valid = positions >= back
        if seq_idx is not None:
            valid = valid & (F.pad(seq_idx, (back, 0), value=-1)[: x.shape[0]] == seq_idx)
        pre = pre + torch.where(valid[:, None], shifted, 0) * weight[:, tap]
    return F.silu(pre) * mask[:, None]


def test_the_conv_kernel_is_no_less_accurate_than_causal_conv1d(device: torch.device, packed: bool) -> None:
    """Against the conv in fp64, the kernel's value, B and C on bf16 inputs err no more than causal-conv1d's own
    forward does, over two batch rows with padding, or packed documents."""
    inner, group_width, width, batch, length = 256, 128, 4, 1 if packed else 2, 1536
    channels, tokens = inner + 2 * group_width, batch * length
    generator = torch.Generator(device=device).manual_seed(_SEED)

    def draw(*shape, scale=1.0):
        return (scale * torch.randn(*shape, generator=generator, device=device)).double()

    x, weight, bias = draw(tokens, channels), draw(channels, width, scale=0.5), draw(channels)
    mask = torch.ones(tokens, device=device, dtype=torch.float64)
    seq_idx = None
    if packed:
        seq_idx = _seq_idx((700, 500, 336), device).reshape(-1)
    else:
        mask[length - 100 : length] = 0
    expected = _conv_reference(x, weight, bias, seq_idx, mask, length)
    low = [tensor.bfloat16() for tensor in (x, weight, bias)]
    ours = torch.cat(conv_forward(*low, seq_idx, mask.bfloat16(), length, inner, group_width), dim=1)
    rows = low[0].view(batch, length, channels).transpose(1, 2)
    documents = None if seq_idx is None else seq_idx.view(batch, length)
    theirs = causal_conv1d_fn(rows, low[1], low[2], seq_idx=documents, activation="silu").transpose(1, 2)
    theirs = theirs.reshape(tokens, channels) * mask.bfloat16()[:, None]
    error, bar = fro_rel_err(ours.double(), expected), fro_rel_err(theirs.double(), expected)
    log(f"  conv (packed={packed}): ours {error:.2e}, causal-conv1d {bar:.2e}")
    assert error <= 1.05 * bar + 1e-7, f"{error:.3e} against causal-conv1d's {bar:.3e}"


def test_a_document_equals_itself_alone(device: torch.device, lengths: tuple[int, ...]) -> None:
    block = _block(device)
    hidden = _hidden(sum(lengths), device)
    with torch.no_grad():
        row = block(hidden, seq_idx=_seq_idx(lengths, device)).float()
        whole = block(hidden).float()
        alone = torch.cat([block(hidden[:, start:stop]).float() for start, stop in _spans(lengths)], dim=1)
    isolated, crossed = max_abs_rel_err(row, alone), max_abs_rel_err(whole, alone)
    log(f"  {len(lengths)} documents: isolated {isolated:.2e}, whole-row control {crossed:.2e}")
    assert isolated <= _ISOLATED, f"a document moved by {isolated}"
    assert crossed >= _CROSSED, f"the whole row moved only {crossed}, so the row tests nothing"


def test_upstreams_scan_refuses_the_marker(device: torch.device, stock_scan, stock_fused) -> None:
    """Upstream's dispatch raises on ``seq_idx`` without ``mamba-ssm``, so a packed row needs both replacements."""
    nemotron_modeling.mamba2_chunk_scan, patched_scan = stock_scan, nemotron_modeling.mamba2_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined, patched_fused = (
        stock_fused,
        nemotron_modeling.mamba2_split_conv1d_scan_combined,
    )
    lengths = _DOCUMENTS["even"]
    try:
        mixer = _block(device).mixer
        try:
            with torch.no_grad():
                nemotron_h.UPSTREAM_MAMBA2_MIXER_FORWARD(
                    mixer, _hidden(sum(lengths), device), seq_idx=_seq_idx(lengths, device)
                )
        except ValueError as error:
            assert "keep packed sequences apart" in str(error), error
        else:
            raise AssertionError("upstream took a packed row, so its dispatch no longer refuses and the pin is moot")
    finally:
        nemotron_modeling.mamba2_chunk_scan = patched_scan
        nemotron_modeling.mamba2_split_conv1d_scan_combined = patched_fused


def _grouped_body(
    hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit, **_kwargs
):
    """The torch body a CUDA row no longer takes, as fla's kernels run it there."""
    output, _ = nemotron_h._grouped_chunk_scan(
        hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit
    )
    return output


def _captured_scan_inputs(device: torch.device) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict]:
    """The scan's inputs from one forward of upstream's mixer, which a training row's fused path bypasses: tensors,
    ``A`` and the remaining arguments."""
    block = _block(device)
    captured: dict[str, torch.Tensor] = {}
    scan = nemotron_modeling.mamba2_chunk_scan

    def capture(hidden_states, dt, A, B, C, **kwargs):
        captured.update(hidden_states=hidden_states.detach(), dt=dt.detach(), B=B.detach(), C=C.detach())
        captured.update(arguments=(A.detach(), kwargs))
        return scan(hidden_states, dt, A, B, C, **kwargs)

    nemotron_modeling.mamba2_chunk_scan = capture
    try:
        with torch.no_grad():
            nemotron_h.UPSTREAM_MAMBA2_MIXER_FORWARD(block.mixer, block.norm(_hidden(_ROW_TOKENS, device)))
    finally:
        nemotron_modeling.mamba2_chunk_scan = scan
    A, kwargs = captured.pop("arguments")
    return captured, A, kwargs


def _scan_and_grads(function, captured, A, kwargs) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    # At fp32, where a leaf's stored gradient keeps what the body computed.
    inputs = {key: value.float().requires_grad_(True) for key, value in captured.items()}
    output = function(**inputs, A=A, **kwargs)
    output.float().pow(2).sum().backward()
    return output.detach().float(), {key: value.grad for key, value in inputs.items()}


def test_the_grouped_body_equals_upstreams(device: torch.device, stock_scan) -> None:
    """On the kernel's fp32 path, where the CPU suite cannot reach a GEMM: output and gradients."""
    captured, A, kwargs = _captured_scan_inputs(device)
    upstream, upstream_grads = _scan_and_grads(stock_scan, captured, A, kwargs)
    ours, grads = _scan_and_grads(_grouped_body, captured, A, kwargs)
    assert max_abs_rel_err(ours, upstream) <= _FP32_SCAN
    for key, upstream_grad in upstream_grads.items():
        assert fro_rel_err(grads[key], upstream_grad) <= _FP32_SCAN, key


def test_the_fla_scan_equals_upstreams(device: torch.device, stock_scan) -> None:
    """The scan a CUDA row takes, against upstream's fp32 body: output and every gradient."""
    captured, A, kwargs = _captured_scan_inputs(device)
    upstream, upstream_grads = _scan_and_grads(stock_scan, captured, A, kwargs)
    ours, grads = _scan_and_grads(nemotron_h._document_chunk_scan, captured, A, kwargs)
    error = fro_rel_err(ours, upstream)
    log(f"  fla scan against upstream's: output {error:.2e}")
    assert error <= _FLA_SCAN, f"output moved by {error}"
    for key, upstream_grad in upstream_grads.items():
        assert fro_rel_err(grads[key], upstream_grad) <= _FLA_SCAN, key


def _gated_norm_results(norm, x, projected, gate_columns, kernel: bool) -> list[torch.Tensor]:
    """Output and the gradients of ``x``, the gate (a column slice of ``projected``, as the mixer's split leaves it)
    and the weight."""
    x = x.detach().clone().requires_grad_(True)
    projected = projected.detach().clone().requires_grad_(True)
    norm.weight.grad = None
    forward = type(norm).forward if kernel else nemotron_h.UPSTREAM_GATED_NORM_FORWARD
    output = forward(norm, x, projected[..., :gate_columns])
    output.float().pow(2).sum().backward()
    return [output.detach().float(), x.grad, projected.grad[..., :gate_columns], norm.weight.grad.clone()]


def test_the_gated_norm_kernel_equals_upstreams(device: torch.device) -> None:
    norm = _block(device).mixer.norm
    with torch.no_grad():
        norm.weight.normal_(1.0, 0.2)
    features = norm.weight.numel()
    generator = torch.Generator(device=device).manual_seed(_SEED)
    x = 3 * torch.randn(1, _ROW_TOKENS, features, generator=generator, device=device)
    projected = torch.randn(1, _ROW_TOKENS, 2 * features, generator=generator, device=device, dtype=torch.bfloat16)
    eager = _gated_norm_results(norm, x, projected, features, kernel=False)
    fused = _gated_norm_results(norm, x, projected, features, kernel=True)
    for name, ours, theirs in zip(("output", "dx", "dgate", "dweight"), fused, eager, strict=True):
        assert fro_rel_err(ours, theirs) <= (_GATED_NORM_BF16 if name == "dgate" else _GATED_NORM), name


def test_the_ssd_kernels_equal_their_eager_forms(device: torch.device) -> None:
    """Bit-equal on the value and the skip, with x read through the conv split's row stride."""
    heads, head_dim = 64, 64
    generator = torch.Generator(device=device).manual_seed(_SEED)
    conv = torch.randn(1, _ROW_TOKENS, 2 * heads * head_dim, generator=generator, device=device, dtype=torch.bfloat16)
    dt = torch.rand(1, _ROW_TOKENS, heads, generator=generator, device=device)
    D = torch.randn(heads, generator=generator, device=device, dtype=torch.bfloat16)
    scan = torch.randn(1, _ROW_TOKENS, heads, head_dim, generator=generator, device=device, dtype=torch.bfloat16)
    grads = {}
    for form in ("eager", "kernel"):
        leaves = [tensor.clone().requires_grad_(True) for tensor in (conv, dt, D, scan)]
        conv_leaf, dt_leaf, d_leaf, scan_leaf = leaves
        x = conv_leaf[..., : heads * head_dim].view(1, _ROW_TOKENS, heads, head_dim)
        if form == "eager":
            value = (x.float() * dt_leaf[..., None]).to(torch.bfloat16)
            skip = scan_leaf.float() + d_leaf[..., None] * x.float()
        else:
            value, skip = scaled_value(x, dt_leaf, torch.bfloat16), ssd_skip(scan_leaf, x, d_leaf)
        (value.float().pow(2).sum() + skip.pow(2).sum()).backward()
        grads[form] = [value.detach(), skip.detach(), *(leaf.grad for leaf in leaves)]
    for name, ours, theirs in zip(
        ("value", "skip", "dx", "ddt", "dD", "dscan"), grads["kernel"], grads["eager"], strict=True
    ):
        # dt and D sum over head_dim (and D over tokens) in another order.
        assert fro_rel_err(ours.float(), theirs.float()) <= (1e-6 if name in ("ddt", "dD") else 0.0), name


def _scan_results(grouped: bool, q, k, v, g, initial_state=None, cu_seqlens=None) -> list[torch.Tensor]:
    leaves = [tensor.clone().requires_grad_(True) for tensor in (q, k, v, g)]
    if initial_state is not None:
        leaves.append(initial_state.clone().requires_grad_(True))
    q, k, v, g = leaves[:4]
    arguments = {
        "initial_state": leaves[4] if initial_state is not None else None,
        "output_final_state": initial_state is not None,
        "cu_seqlens": cu_seqlens,
    }
    if grouped:
        output, final_state = grouped_chunk_scan(q, k, v, g, 1.0, **arguments)
    else:
        group = v.shape[2] // q.shape[2]
        q, k = q.repeat_interleave(group, dim=2), k.repeat_interleave(group, dim=2)
        output, final_state = chunk_simple_gla(q, k, v, g, scale=1.0, state_v_first=True, **arguments)
    loss = output.float().pow(2).sum() + (0 if final_state is None else final_state.pow(2).sum())
    loss.backward()
    return [output.detach(), *([] if final_state is None else [final_state.detach()]), *(leaf.grad for leaf in leaves)]


def test_the_grouped_scan_equals_flas(device: torch.device, case: str) -> None:
    """Bit-equal to fla's scan on per-head copies of the group's query and key, the state and query/key-gradient
    kernels being fla's with the key read by group; the gate's gradient sums its key blocks in another order and
    reads the backward's bf16 states."""
    config = NEMOTRON_H_RELEASE_TEXT_CONFIG
    key_heads, value_heads = config["n_groups"], config["mamba_num_heads"]
    key_dim, value_dim = config["ssm_state_size"], config["mamba_head_dim"]
    batch, tokens = (2, 1000) if case == "state" else (1, _ROW_TOKENS)
    generator = torch.Generator(device=device).manual_seed(_SEED)

    def draw(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, generator=generator, device=device, dtype=dtype)

    q, k = (0.3 * draw(batch, tokens, key_heads, key_dim) for _ in range(2))
    v = draw(batch, tokens, value_heads, value_dim)
    g = -0.2 * torch.rand(batch, tokens, value_heads, generator=generator, device=device)
    arguments = {}
    if case == "state":
        arguments["initial_state"] = 0.1 * draw(batch, value_heads, value_dim, key_dim, dtype=torch.float32)
    if case == "documents":
        arguments["cu_seqlens"] = torch.tensor([0, *_DOCUMENTS["skewed"]]).cumsum(0).to(device)
    grouped = _scan_results(True, q, k, v, g, **arguments)
    stock = _scan_results(False, q, k, v, g, **arguments)
    # Output, then the final state when carried, then the gradients of q, k, v and g. Where fla's reference takes
    # Halo's torch query/key gradient, q, k and g's gradients sum in another order than the grouped kernel's.
    first_gradient = 2 if case == "state" else 1
    gradients_of = dict(zip(("q", "k", "v", "g"), range(first_gradient, first_gradient + 4), strict=True))
    torch_order = uses_torch_gated_backward()
    for index, (ours, theirs) in enumerate(zip(grouped, stock, strict=True)):
        if torch_order and index in (gradients_of["q"], gradients_of["k"], gradients_of["g"]):
            assert fro_rel_err(ours, theirs) <= _GROUPED_DQKWG, f"{case}: result {index} against the torch form"
        elif index == gradients_of["g"]:
            assert fro_rel_err(ours, theirs) <= _GATE_GRADIENT_ORDER, f"{case}: the gate's gradient"
        else:
            assert torch.equal(ours, theirs), f"{case}: result {index} differs"


def _block_results(block, hidden, **kwargs) -> dict[str, torch.Tensor]:
    """Output, input gradient and every trained parameter's gradient of one forward and backward."""
    block.zero_grad(set_to_none=True)
    hidden = hidden.detach().clone().requires_grad_(True)
    output = block(hidden, **kwargs)
    output.backward(torch.ones_like(output))
    results = {"output": output.detach(), "input": hidden.grad}
    return results | {name: parameter.grad for name, parameter in block.named_parameters() if parameter.requires_grad}


def test_the_fused_mixer_equals_upstreams_forward(
    device: torch.device, lengths: tuple[int, ...] | None, lora: bool
) -> None:
    """With LoRA on in_proj and out_proj, the LoRA row's targets, only the adapters train, and the projections run
    their adapters' forward."""
    block = _block(device)
    with torch.no_grad():
        block.mixer.D.normal_()
        block.mixer.norm.weight.normal_(1.0, 0.2)
    if lora:
        adapters = LoraConfig(r=16, lora_alpha=32, target_modules=["in_proj", "out_proj"], init_lora_weights=False)
        block = inject_adapter_in_model(adapters, block).to(device=device, dtype=torch.bfloat16)
        for name, parameter in block.named_parameters():
            parameter.requires_grad_("lora_" in name)
    hidden = _hidden(_ROW_TOKENS if lengths is None else sum(lengths), device)
    kwargs = {} if lengths is None else {"seq_idx": _seq_idx(lengths, device)}
    fused = _block_results(block, hidden, **kwargs)
    fused_forward = type(block.mixer).forward
    type(block.mixer).forward = nemotron_h.UPSTREAM_MAMBA2_MIXER_FORWARD
    try:
        upstream = _block_results(block, hidden, **kwargs)
    finally:
        type(block.mixer).forward = fused_forward
    for name, ours in fused.items():
        assert fro_rel_err(ours.float(), upstream[name].float()) <= _FUSED_MIXER, name


def test_a_replayed_recompute_equals_a_full_one(device: torch.device) -> None:
    """Halo's recompute scope keeps the first pass's projections and scan for the recompute: bit-equal to recomputing,
    but for the conv weight's run-to-run order. The first scoped step keeps nothing, as no recompute has yet shown the
    allocator a training step's peak."""
    block = _checkpointed(_block(device), True)
    hidden = _hidden(_ROW_TOKENS, device)
    plain = block._gradient_checkpointing_func
    full = _block_results(block, hidden)
    block._gradient_checkpointing_func = scoped_checkpoint_func(plain)
    _block_results(block, hidden)
    replayed = _block_results(block, hidden)
    ledger = nemotron_h._replay_ledgers[hidden.device]
    assert ledger.most_held > 0, "the second scoped step kept nothing to replay"
    assert ledger.held == 0, f"{ledger.held} bytes stayed held past the recompute"
    for name, ours in replayed.items():
        bar = _CONV_WEIGHT_RUN_TO_RUN if name.endswith("conv1d.weight") else 0.0
        assert fro_rel_err(ours.float(), full[name].float()) <= bar, name


def test_every_grouped_dqkwg_config_equals_the_torch_form(device: torch.device, packed: bool) -> None:
    """Each launch configuration the autotuner may pick, against Halo's torch query/key gradient: fla refuses its own
    kernel on Hopper under Triton [3.4.0, 3.7.1) for a codegen fault, so this one is checked config by config, rows
    and packed documents."""
    config = NEMOTRON_H_RELEASE_TEXT_CONFIG
    generator = torch.Generator(device=device).manual_seed(_SEED)
    shape = (1, _ROW_TOKENS)
    q, k = (0.3 * torch.randn(*shape, config["n_groups"], config["ssm_state_size"], generator=generator, device=device,
                              dtype=torch.bfloat16) for _ in range(2))  # fmt: skip
    v = torch.randn(*shape, config["mamba_num_heads"], config["mamba_head_dim"], generator=generator, device=device,
                    dtype=torch.bfloat16)  # fmt: skip
    g = -0.2 * torch.rand(*shape, config["mamba_num_heads"], generator=generator, device=device)
    cu_seqlens = torch.tensor([0, *_DOCUMENTS["skewed"]]).cumsum(0).to(device) if packed else None
    autotuner = grouped_ssd_scan._grouped_bwd_dqkwg_kernel.fn
    grouped, configs = grouped_ssd_scan._grouped_dqkwg, autotuner.configs

    def torch_form(q, k, v, do, h, dh, g, scale, cu_seqlens, _chunks, chunk_indices, _out):
        dq, dk, _, dg = chunk_bwd_dqkwg_torch(
            q, k, v, do, h, dh, g=g, scale=scale, state_v_first=True, cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )  # fmt: skip
        return dq, dk, dg

    try:
        grouped_ssd_scan._grouped_dqkwg = torch_form
        reference = _scan_results(True, q, k, v, g, cu_seqlens=cu_seqlens)
        grouped_ssd_scan._grouped_dqkwg = grouped
        for launch in configs:
            autotuner.configs, autotuner.cache = [launch], {}
            ours = _scan_results(True, q, k, v, g, cu_seqlens=cu_seqlens)
            for name, mine, theirs in zip(("o", "dq", "dk", "dv", "dg"), ours, reference, strict=True):
                assert fro_rel_err(mine.float(), theirs.float()) <= _GROUPED_DQKWG, f"{launch}: {name}"
    finally:
        grouped_ssd_scan._grouped_dqkwg = grouped
        autotuner.configs, autotuner.cache = configs, {}


def _checkpointed(block, use_reentrant: bool | None):
    """The layer's own checkpoint path, as a trainer enables it."""
    block.gradient_checkpointing = use_reentrant is not None
    if use_reentrant is not None:
        block._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=use_reentrant)
    return block


def _loss_and_grads(
    block, hidden, use_reentrant: bool | None, **kwargs
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    block.zero_grad(set_to_none=True)
    loss = _checkpointed(block, use_reentrant)(hidden, **kwargs).float().pow(2).mean()
    loss.backward()
    return loss.detach(), {name: param.grad.clone() for name, param in block.named_parameters()}


def test_every_gc_mode_equals_no_gc(
    device: torch.device, use_reentrant: bool, lengths: tuple[int, ...] | None
) -> None:
    block = _block(device)
    tokens = _ROW_TOKENS if lengths is None else sum(lengths)
    hidden = _hidden(tokens, device).requires_grad_(True)
    kwargs = {} if lengths is None else {"seq_idx": _seq_idx(lengths, device)}
    plain_loss, plain_grads = _loss_and_grads(block, hidden, None, **kwargs)
    loss, grads = _loss_and_grads(block, hidden, use_reentrant, **kwargs)
    assert loss.isfinite() and max_abs_rel_err(loss, plain_loss) <= _GC_GRAD_REL
    for name, plain in plain_grads.items():
        assert fro_rel_err(grads[name], plain) <= _GC_GRAD_REL, name


def test_the_recompute_stays_under_its_bar(device: torch.device, tokens: int) -> None:
    """Fails the fit table this row's bar underwrites: the recompute is the family's peak layer per token."""
    block = _block(device)
    hidden = _hidden(tokens, device).requires_grad_(True)
    grads_bytes = sum(parameter.numel() * parameter.element_size() for parameter in block.parameters())
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    _loss_and_grads(block, hidden, True)
    peak = torch.cuda.max_memory_allocated(device) - base - grads_bytes
    per_token = peak / tokens / 2**20
    log(f"  recompute peak at S={tokens}: {per_token:.3f} MB/token")
    assert per_token <= _RECOMPUTE_MB_PER_TOKEN, f"{per_token} MB/token"


def _layer_milliseconds(device: torch.device, lengths: tuple[int, ...] | None) -> float:
    """One layer's reentrant forward and backward, median over a few passes after the first."""
    block = _block(device)
    tokens = _ROW_TOKENS if lengths is None else sum(lengths)
    hidden = _hidden(tokens, device).requires_grad_(True)
    kwargs = {} if lengths is None else {"seq_idx": _seq_idx(lengths, device)}
    times = []
    for _ in range(_TIMED_PASSES + 1):
        torch.cuda.synchronize()
        start = time.perf_counter()
        _loss_and_grads(block, hidden, True, **kwargs)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times[1:])


def _compiled_triton_variants() -> int:
    """Compiled kernels and autotuned picks held by every Triton function of fla and Halo's kernels loaded so far."""
    count, seen = 0, set()
    for name, module in list(sys.modules.items()):
        if not name.startswith(("fla.", "halo.kernels.")):
            continue
        for function in vars(module).values():
            wrappers = (triton.runtime.Heuristics, triton.runtime.Autotuner)
            while isinstance(function, wrappers) and id(function) not in seen:
                seen.add(id(function))
                count += len(getattr(function, "cache", {}))
                function = function.fn
            if isinstance(function, triton.runtime.JITFunction) and id(function) not in seen:
                seen.add(id(function))
                count += sum(len(binder[0]) for binder in function.device_caches.values())
    return count


def test_the_load_warmup_leaves_no_kernel_to_compile(device: torch.device) -> None:
    """Run first in its process: after ``warm_mamba_kernels``, a training forward and backward of a whole row and of
    packed documents compiles and tunes nothing, so no step of an EP run stalls its peers on a compile."""
    block = _block(device)
    nemotron_h.warm_nemotron_h_kernels(block)
    warmed = _compiled_triton_variants()
    assert warmed > 0, "premise: the warm-up compiled the fused mixer's kernels"
    for lengths in (None, _DOCUMENTS["skewed"]):
        kwargs = {} if lengths is None else {"seq_idx": _seq_idx(lengths, device)}
        hidden = _hidden(_ROW_TOKENS, device).requires_grad_(True)
        block(hidden, **kwargs).sum().backward()
    torch.cuda.synchronize(device)
    assert _compiled_triton_variants() == warmed


def test_a_narrow_mixer_takes_the_torch_scan(device: torch.device) -> None:
    """Heads and states under the 16 a tensor-core dot takes, as the test roster's tiny Nemotron-H has: the block trains
    on CUDA through the torch scan, as on the CPU, instead of raising in a kernel."""
    config = NemotronHConfig(**tiny_lightning_config())
    config._attn_implementation = "sdpa"
    layer = next(i for i, kind in enumerate(config.layers_block_type) if kind in ("mamba", "linear_attention"))
    torch.manual_seed(_SEED)
    block = nemotron_modeling.NemotronHBlock(config, layer_idx=layer).float()
    assert min(block.mixer.head_dim, block.mixer.ssm_state_size) < 16, "premise: a mixer narrower than a dot"
    hidden = torch.randn(1, 256, config.hidden_size)
    results = []
    # The image's TF32 default would round the CUDA side's matmuls; this compares the scan path, so fp32 throughout.
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    for where in ("cpu", device):
        model = copy.deepcopy(block).to(where)
        leaf = hidden.detach().to(where).requires_grad_(True)
        model(leaf).square().mean().backward()
        results.append((leaf.grad.cpu(), {n: p.grad.cpu() for n, p in model.named_parameters() if p.grad is not None}))
    (cpu_input, cpu_params), (gpu_input, gpu_params) = results
    errors = {"input": fro_rel_err(gpu_input, cpu_input)}
    errors |= {name: fro_rel_err(gpu_params[name], want) for name, want in cpu_params.items()}
    log(f"  narrow mixer, CUDA against CPU: worst {max(errors.values()):.1e} ({max(errors, key=errors.get)})")
    assert max(errors.values()) <= _FP32_SCAN, errors


def test_the_widened_output_configs_equal_flas_pick(device: torch.device) -> None:
    """On Hopper the scan's output kernel also tunes over whole 128-wide key blocks; at the release's shape each added
    config writes fla's own pick's output bit for bit."""
    if torch.cuda.get_device_capability(device) != (9, 0):
        return
    config = NEMOTRON_H_RELEASE_TEXT_CONFIG
    generator = torch.Generator(device=device).manual_seed(_SEED)
    shape = (1, _ROW_TOKENS)

    def draw(*rest, scale=1.0):
        return (scale * torch.randn(*shape, *rest, generator=generator, device=device)).bfloat16()

    q, k = (draw(config["n_groups"], config["ssm_state_size"], scale=0.3) for _ in range(2))
    v = draw(config["mamba_num_heads"], config["mamba_head_dim"])
    gate = -0.2 * torch.rand(*shape, config["mamba_num_heads"], generator=generator, device=device)
    gate, layout = grouped_ssd_scan.grouped_scan_context(gate, None, None)
    states, _ = grouped_ssd_scan._forward_states(k, v, gate, None, False, None, layout, k.dtype)
    tuner = fla_launch.triton_autotuner(fla_chunk_o.chunk_fwd_kernel_o)
    configs = list(tuner.configs)

    def output(launch):
        tuner.configs, tuner.cache = [launch], {}
        return fla_chunk_o.chunk_fwd_o(q, k, v, states, g=gate, scale=1.0, state_v_first=True, chunk_size=64)

    try:
        stock = output(next(launch for launch in configs if launch.kwargs == {"BK": 64, "BV": 64}))
        for launch in fla_launch._HOPPER_CHUNK_O_CONFIGS:
            assert torch.equal(output(launch), stock), launch
    finally:
        tuner.configs, tuner.cache = configs, {}


def test_the_relu_squared_kernel_equals_the_modelings(device: torch.device) -> None:
    """The patched relu2, bit for bit upstream's ``ReLUSquaredActivation`` forward and backward: zeros, negatives, NaN,
    a partial last block and an empty input, in bf16 and fp32."""
    patched = ReLUSquaredActivation()
    assert type(patched).forward is not nemotron_h.UPSTREAM_RELU_SQUARED_FORWARD, "premise: the patch is applied"
    stock = functools.partial(nemotron_h.UPSTREAM_RELU_SQUARED_FORWARD, patched)
    for dtype in (torch.bfloat16, torch.float32):
        for numel in (0, 4096 * 3 + 7, 1 << 20):
            x = torch.randn(numel, device=device, dtype=dtype) * 3
            if numel:
                x[:5] = torch.tensor([0.0, -0.0, float("nan"), -2.0, 1e-30], device=device, dtype=dtype)
            grad = torch.randn_like(x)
            results = []
            for activation in (stock, patched):
                leaf = x.clone().requires_grad_(True)
                out = activation(leaf)
                out.backward(grad)
                results.append((out.detach(), leaf.grad))
            for ours, theirs in zip(results[1], results[0], strict=True):
                assert torch.equal(ours.nan_to_num(7.0), theirs.nan_to_num(7.0)), (dtype, numel)
                assert torch.equal(ours.isnan(), theirs.isnan()), (dtype, numel)


@gpu_test_main(exact_world_size=1, prefix="nemotron_mamba_mixer")
def run(ctx):
    stock_scan = nemotron_modeling.mamba2_chunk_scan
    stock_fused = nemotron_modeling.mamba2_split_conv1d_scan_combined
    apply_nemotron_h_patches()
    # As a model load does: fla's own scan, the grouped scan's reference, refuses Hopper's gated backward without it.
    register_torch_gated_backward()
    device = ctx.device
    checks: dict[str, bool] = {}
    # First: it counts the compiles a step adds, which every later check would already have made.
    record_check(
        checks,
        "the_load_warmup_leaves_no_kernel_to_compile",
        lambda: test_the_load_warmup_leaves_no_kernel_to_compile(device),
    )
    record_check(checks, "the_conv_kernel_runs", lambda: test_the_conv_kernel_runs(device))
    for packed in (False, True):
        record_check(
            checks,
            f"the_conv_kernel_is_no_less_accurate_than_causal_conv1d[packed={packed}]",
            functools.partial(test_the_conv_kernel_is_no_less_accurate_than_causal_conv1d, device, packed),
        )
    for name, lengths in _DOCUMENTS.items():
        record_check(
            checks,
            f"a_document_equals_itself_alone[{name}]",
            functools.partial(test_a_document_equals_itself_alone, device, lengths),
        )
    record_check(
        checks,
        "upstreams_scan_refuses_the_marker",
        lambda: test_upstreams_scan_refuses_the_marker(device, stock_scan, stock_fused),
    )
    record_check(
        checks, "the_grouped_body_equals_upstreams", lambda: test_the_grouped_body_equals_upstreams(device, stock_scan)
    )
    record_check(
        checks, "the_fla_scan_equals_upstreams", lambda: test_the_fla_scan_equals_upstreams(device, stock_scan)
    )
    for packed in (False, True):
        record_check(
            checks,
            f"every_grouped_dqkwg_config_equals_the_torch_form[packed={packed}]",
            functools.partial(test_every_grouped_dqkwg_config_equals_the_torch_form, device, packed),
        )
    for case in ("row", "documents", "state"):
        record_check(
            checks,
            f"the_grouped_scan_equals_flas[{case}]",
            functools.partial(test_the_grouped_scan_equals_flas, device, case),
        )
    for name, lengths in (("whole_row", None), ("documents", _DOCUMENTS["skewed"])):
        for lora in (False, True):
            record_check(
                checks,
                f"the_fused_mixer_equals_upstreams_forward[{name}-lora={lora}]",
                functools.partial(test_the_fused_mixer_equals_upstreams_forward, device, lengths, lora),
            )
    record_check(
        checks, "a_replayed_recompute_equals_a_full_one", lambda: test_a_replayed_recompute_equals_a_full_one(device)
    )
    record_check(
        checks, "the_gated_norm_kernel_equals_upstreams", lambda: test_the_gated_norm_kernel_equals_upstreams(device)
    )
    record_check(
        checks, "the_ssd_kernels_equal_their_eager_forms", lambda: test_the_ssd_kernels_equal_their_eager_forms(device)
    )
    record_check(
        checks,
        "the_relu_squared_kernel_equals_the_modelings",
        lambda: test_the_relu_squared_kernel_equals_the_modelings(device),
    )
    record_check(
        checks, "a_narrow_mixer_takes_the_torch_scan", lambda: test_a_narrow_mixer_takes_the_torch_scan(device)
    )
    record_check(
        checks,
        "the_widened_output_configs_equal_flas_pick",
        lambda: test_the_widened_output_configs_equal_flas_pick(device),
    )
    for use_reentrant in (True, False):
        for name, lengths in (("whole_row", None), ("documents", _DOCUMENTS["even"])):
            record_check(
                checks,
                f"every_gc_mode_equals_no_gc[reentrant={use_reentrant}-{name}]",
                functools.partial(test_every_gc_mode_equals_no_gc, device, use_reentrant, lengths),
            )
    for tokens in (_ROW_TOKENS, _LONG_ROW_TOKENS):
        record_check(
            checks,
            f"the_recompute_stays_under_its_bar[{tokens}]",
            functools.partial(test_the_recompute_stays_under_its_bar, device, tokens),
        )
    metrics = {"layer_ms[whole_row]": _layer_milliseconds(device, None)}
    metrics.update({f"layer_ms[{name}]": _layer_milliseconds(device, lengths) for name, lengths in _DOCUMENTS.items()})
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
