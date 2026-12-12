"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan on fla's chunked kernels on CUDA
and per group and per document in torch elsewhere, and the two values no serving engine reads the way upstream's
trainer does. Idempotent; a moved upstream signature fails loud. The composite's head accessors, which change no
forward, are set at import."""

import functools
import logging
from types import ModuleType
from typing import NamedTuple

import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from torch import nn
from transformers.activations import ReLUSquaredActivation
from transformers.utils.import_utils import is_causal_conv1d_available

from halo.env import env_flag
from halo.kernels.grouped_gated_norm import grouped_gated_rms_norm
from halo.kernels.grouped_ssd_scan import grouped_chunk_scan
from halo.kernels.mamba_scan_norm import mamba_mixer, replayed_linear
from halo.kernels.mamba_ssd import scaled_value, ssd_skip
from halo.kernels.relu_squared import relu_squared
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.row_documents import row_documents
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.collectives import combine_across_ranks
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Documents share a scan while the padded batch they make costs at most this over their tokens. A short document's cost
# is mostly the scan's own, so a row of them gains from sharing, and a skewed row pays the longest for every member.
_MAX_PADDED_AREA = 1.25
# fla's operand dtype for C, B and x·dt; its kernels accumulate in fp32, and the gate and state stay fp32.
FLA_SCAN_INPUT_DTYPE = torch.bfloat16
# Device share up to which a checkpoint's first pass keeps a Mamba layer's projections, scan and norm outputs for its
# recompute to replay, counted on the step's measured peak; past it the recompute computes them again. EP's dropless
# routing needs the headroom.
REPLAY_BUDGET_FRACTION = 0.75
# Tokens of a warm-up row: the fused scan's autotuner keys on no length, so what it picks here serves every row.
WARM_TOKENS = 4096
# Share of a device's memory a step's measured peak and the activations adaptive checkpointing keeps may reach together.
CHECKPOINT_BUDGET_FRACTION = 0.85
# Margin on a kept layer's measured activations: an MoE layer's moves with the tokens routed to the rank's experts.
KEPT_LAYER_MARGIN = 1.25
# Block types whose forward adaptive checkpointing may keep instead of recomputing, cheapest per byte first; the
# release's blocks name attention ``full_attention`` though its config lists ``attention``.
KEEPABLE_BLOCK_TYPES = ("full_attention", "attention", "moe")
# The upstream originals, read here before apply_nemotron_h_patches replaces them.
UPSTREAM_MAMBA2_CHUNK_SCAN = nemotron_modeling.mamba2_chunk_scan
UPSTREAM_MAMBA2_SPLIT_CONV1D_SCAN_COMBINED = nemotron_modeling.mamba2_split_conv1d_scan_combined
UPSTREAM_MAMBA2_MIXER_INIT = nemotron_modeling.NemotronHMamba2Mixer.__init__
UPSTREAM_MAMBA2_MIXER_FORWARD = nemotron_modeling.NemotronHMamba2Mixer.forward
UPSTREAM_GATED_NORM_FORWARD = nemotron_modeling.NemotronHRMSNormGated.forward
UPSTREAM_RELU_SQUARED_FORWARD = ReLUSquaredActivation.forward
UPSTREAM_RADIO_LAYER_SCALE_INIT = radio_modeling.RadioLayerScale.__init__
# None on a PEFT release without it, which apply_nemotron_h_patches refuses.
UPSTREAM_PEFT_MAMBA_TARGET_CHECK = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)


class _RowLayout(NamedTuple):
    """Every document in row-major order: each row's lengths, the documents sharing a padded batch, longest first, and
    their bounds in the flattened rows, on the rows' device and on the host."""

    lengths_per_row: tuple[tuple[int, ...], ...]
    batches: tuple[tuple[int, ...], ...]
    cu_seqlens: torch.Tensor
    cu_seqlens_cpu: torch.Tensor


def _padded_batches(lengths: list[int]) -> tuple[tuple[int, ...], ...]:
    batches: list[list[int]] = []
    tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= _MAX_PADDED_AREA * (
            tokens + lengths[index]
        ):
            batches[-1].append(index)
            tokens += lengths[index]
        else:
            batches.append([index])
            tokens = lengths[index]
    return tuple(tuple(batch) for batch in batches)


def _resolve_row_layout(seq_idx: torch.Tensor) -> _RowLayout:
    batch, length = seq_idx.shape
    per_row: list[list[int]] = [[] for _ in range(batch)]
    for document in row_documents(seq_idx, None, batch, length, seq_idx.device):
        per_row[document.row].append(document.stop - document.start)
    lengths = [length for row_lengths in per_row for length in row_lengths]
    cu_seqlens_cpu = F.pad(torch.tensor(lengths, dtype=torch.long).cumsum(0), (1, 0))
    return _RowLayout(
        tuple(tuple(row_lengths) for row_lengths in per_row),
        _padded_batches(lengths),
        cu_seqlens_cpu.to(seq_idx.device),
        cu_seqlens_cpu,
    )


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_layout = TensorMemo(_resolve_row_layout)


class _ReplayLedger:
    """Per device, the replay bytes the first passes hold now and at most, and whether a recompute has run: the
    allocator's peak only measures a training step once one has. The peak is read once per step, when the step's first
    layer asks with nothing held, as reading it builds the allocator's whole statistics."""

    def __init__(self):
        self.held = 0
        self.most_held = 0
        self.recomputed = False
        self.peak_without_replay = 0

    def admits(self, device: torch.device, nbytes: int) -> bool:
        """Whether ``nbytes`` more stay within the budget on top of the step's peak without replay, which the
        allocator's peak less the most this ledger ever held bounds."""
        if not self.recomputed:
            return False
        if self.held == 0:
            self.peak_without_replay = torch.cuda.max_memory_allocated(device) - self.most_held
        budget = REPLAY_BUDGET_FRACTION * torch.cuda.get_device_properties(device).total_memory
        return self.peak_without_replay + self.held + nbytes <= budget

    def keep(self, nbytes: int) -> None:
        self.held += nbytes
        self.most_held = max(self.most_held, self.held)

    def release(self, nbytes: int) -> None:
        self.held -= nbytes
        self.recomputed = True


_replay_ledgers: dict[torch.device, _ReplayLedger] = {}


def _resolve_time_step(dt, dt_bias, dt_softplus, dt_limit) -> torch.Tensor:
    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    return torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()


def _fla_chunk_scan(
    hidden_states, dt, A, B, C, D, dt_bias, initial_states, dt_softplus, dt_limit, layout, output_final_state
):
    """The scan as fla's scalar-gated linear attention: per head ``q = C``, ``k = B``, ``v = x·dt``, log gate ``A·dt``,
    scale 1, then ``D·x``, with each group's B and C shared by its heads. Documents of a ``layout`` each start from a
    zero state. Returns the fp32 output and, if asked, the ``[batch, heads, head_dim, state]`` state past the last
    token."""
    batch, length, heads, head_dim = hidden_states.shape
    dt = _resolve_time_step(dt, dt_bias, dt_softplus, dt_limit)
    q, k = (tensor.to(FLA_SCAN_INPUT_DTYPE) for tensor in (C, B))
    v = scaled_value(hidden_states, dt, FLA_SCAN_INPUT_DTYPE)
    g = A.float() * dt
    bounds = {}
    if layout is not None:
        q, k, v, g = (tensor.flatten(0, 1)[None] for tensor in (q, k, v, g))
        bounds = {"cu_seqlens": layout.cu_seqlens, "cu_seqlens_cpu": layout.cu_seqlens_cpu}
    output, final_state = grouped_chunk_scan(
        q,
        k,
        v,
        g,
        1.0,
        initial_state=None if initial_states is None else initial_states.float(),
        output_final_state=output_final_state,
        **bounds,
    )
    return ssd_skip(output.view(batch, length, heads, head_dim), hidden_states, D), final_state


def _grouped_chunk_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit):
    """Upstream's chunk scan, with the state contractions per group, as a group's heads share B and C and upstream
    copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state;
    g a group and q a head within it. Returns the output and the state past the last chunk."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = _resolve_time_step(dt, dt_bias, dt_softplus, dt_limit)

    hidden_states = hidden_states.float()
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        for tensor in (hidden_states * dt[..., None], A.to(hidden_states.dtype) * dt, B.float(), C.float())
    )
    chunks = x.shape[1]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    L = torch.exp(nemotron_modeling.segment_sum(A))
    G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
    M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
    del G, L
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
    del M

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
    del x_decay

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decay_chunk = nemotron_modeling.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def _split_documents(tensor: torch.Tensor, lengths_per_row: tuple[tuple[int, ...], ...]) -> list[torch.Tensor]:
    """One split per row, as one slice per document would zero-fill the whole row per document in the backward."""
    return [
        piece for row, lengths in zip(tensor.unbind(0), lengths_per_row, strict=True) for piece in row.split(lengths)
    ]


def _padded_stack(pieces: list[torch.Tensor]) -> torch.Tensor:
    longest = pieces[0].shape[0]
    return torch.stack(
        [
            piece
            if piece.shape[0] == longest
            else F.pad(piece, (0, 0) * (piece.dim() - 1) + (0, longest - piece.shape[0]))
            for piece in pieces
        ]
    )


def _scan_documents(layout: _RowLayout, hidden_states, dt, A, B, C, **scan_arguments) -> torch.Tensor:
    """Each document alone from a zero state, chunks counted from its first token, whichever row and batch it takes."""
    pieces = [_split_documents(tensor, layout.lengths_per_row) for tensor in (hidden_states, dt, B, C)]
    lengths = [length for row in layout.lengths_per_row for length in row]
    outputs: list[torch.Tensor | None] = [None] * len(lengths)
    for batch in layout.batches:
        hidden_batch, dt_batch, b_batch, c_batch = (_padded_stack([part[i] for i in batch]) for part in pieces)
        scanned, _ = _grouped_chunk_scan(
            hidden_batch, dt_batch, A, b_batch, c_batch, initial_states=None, **scan_arguments
        )
        for index, row in zip(batch, scanned.unbind(0), strict=True):
            outputs[index] = row[: lengths[index]]
    return torch.cat(outputs).reshape(hidden_states.shape)


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """fla's kernels on CUDA, whose chunking leaves ``chunk_size`` unread as the result does not depend on it; the torch
    scan elsewhere. Autocast off, as it would run the state contractions of the fp32 torch body in bf16."""
    scan_arguments = {"D": D, "dt_bias": dt_bias, "dt_softplus": dt_softplus, "dt_limit": dt_limit}
    with torch.autocast(hidden_states.device.type, enabled=False):
        layout = None if seq_idx is None else _row_layout(seq_idx)
        if layout is not None and sum(map(len, layout.lengths_per_row)) == hidden_states.shape[0]:
            layout = None
        if layout is not None and (initial_states is not None or return_final_states):
            raise ValueError(
                "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                "training rows, which take none."
            )
        if hidden_states.is_cuda:
            output, final_state = _fla_chunk_scan(
                hidden_states,
                dt,
                A,
                B,
                C,
                initial_states=initial_states,
                layout=layout,
                output_final_state=return_final_states,
                **scan_arguments,
            )
        elif layout is not None:
            return _scan_documents(layout, hidden_states, dt, A, B, C, chunk_size=chunk_size, **scan_arguments)
        else:
            output, final_state = _grouped_chunk_scan(
                hidden_states, dt, A, B, C, chunk_size, initial_states=initial_states, **scan_arguments
            )
    return (output, final_state) if return_final_states else output


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None


def _takes_fused_scan(mixer, hidden_states, cache) -> bool:
    """A training row on CUDA with ``causal-conv1d`` and the SiLU conv, whose norm groups hold whole heads of a
    power-of-two size, and whose heads and states are at least the 16 wide a tensor-core dot takes, as the fused
    kernels read them; a cache's carried state takes upstream's forward and the scan patch."""
    group_size, head_dim = mixer.norm.group_size, mixer.head_dim
    return (
        cache is None
        and min(head_dim, mixer.ssm_state_size) >= 16
        and hidden_states.is_cuda
        and mixer.activation in ("silu", "swish")
        and is_causal_conv1d_available()
        and group_size % head_dim == 0
        and not group_size & (group_size - 1)
        and not head_dim & (head_dim - 1)
    )


def _replay_slot(mixer, hidden_states) -> tuple[dict | None, bool]:
    """``(slot, replaying)``: inside a training checkpoint, the layer's replay slot when the recompute finds it filled,
    or when the first pass can fill it within ``REPLAY_BUDGET_FRACTION`` of the device on top of the measured step
    peak; ``None`` elsewhere, the first step included. Plain ``nn.Linear`` projections only, as a replay hands back the
    projection's output without its adapters' forward."""
    scope = active_recompute_scope()
    if scope is None or not scope.grad_enabled:
        return None, False
    if type(mixer.in_proj) is not nn.Linear or type(mixer.out_proj) is not nn.Linear:
        return None, False
    slot = scope.slot(mixer, "fused_mixer")
    ledger = _replay_ledgers.setdefault(hidden_states.device, _ReplayLedger())
    if scope.is_recompute:
        ledger.release(slot.get("bytes", 0))
        return (slot, True) if "projected" in slot else (None, False)
    tokens = hidden_states.numel() // hidden_states.shape[-1]
    # Both projections' outputs, the conv's, the scan's and the norm's, v and the copied B and C at the activations'
    # width; dt, the gate and its chunk sums in fp32.
    features = mixer.in_proj.out_features + 3 * mixer.intermediate_size + mixer.out_proj.out_features
    features += 2 * mixer.n_groups * mixer.ssm_state_size + mixer.conv_dim
    nbytes = tokens * (features * hidden_states.element_size() + 3 * mixer.num_heads * 4)
    if not ledger.admits(hidden_states.device, nbytes):
        return None, False
    ledger.keep(nbytes)
    slot["bytes"] = nbytes
    return slot, False


def _fused_mixer_forward(mixer, hidden_states, attention_mask, kwargs) -> torch.Tensor:
    """Upstream's chunked forward with no cache, between the two projections in one fused op. Inside a training
    checkpoint the first pass keeps both projections' outputs and the fused op's, and the recompute replays them, so
    it runs no forward of the GEMMs, the conv, the scan or the norm again."""
    hidden_states = nemotron_modeling.apply_mask_to_padding_states(hidden_states, attention_mask)
    slot, replaying = _replay_slot(mixer, hidden_states)
    if replaying:
        projected = replayed_linear(hidden_states, mixer.in_proj, {"output": slot.pop("projected")})
    else:
        projected = mixer.in_proj(hidden_states)
    seq_idx = kwargs.get("seq_idx")
    with torch.autocast(hidden_states.device.type, enabled=False):
        layout = None if seq_idx is None else _row_layout(seq_idx)
        bounds = {}
        if layout is not None and sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
            bounds = {"cu_seqlens": layout.cu_seqlens, "cu_seqlens_cpu": layout.cu_seqlens_cpu}
        replay = {key: slot.pop(key) for key in ("conv", "o", "rstd", "y", "scan")} if replaying else {}
        scan_output = mamba_mixer(
            projected,
            mixer.conv1d.weight.squeeze(1),
            mixer.conv1d.bias,
            mixer.dt_bias,
            mixer.A_log,
            mixer.D,
            mixer.norm.weight,
            (mixer.num_heads, mixer.head_dim, mixer.n_groups, mixer.ssm_state_size),
            mixer.time_step_limit,
            mixer.norm.group_size,
            mixer.norm.variance_epsilon,
            seq_idx=None if seq_idx is None else seq_idx.contiguous(),
            mask=attention_mask,
            replay=replay,
            **bounds,
        )
    if replaying:
        return replayed_linear(scan_output, mixer.out_proj, {"output": slot.pop("out")})
    out = mixer.out_proj(scan_output)
    if slot is not None:
        kept = ("conv", "o", "rstd", "y", "scan")
        slot.update(projected=projected, out=out, **{key: replay[f"keep_{key}"] for key in kept})
    return out


def warm_nemotron_h_kernels(model: nn.Module) -> None:
    """Compile and tune the fused mixer's kernels, forward and backward, for a whole row and for packed documents,
    once per CUDA mixer layout of ``model``, and the relu2 kernel per CUDA dtype, on synthetic inputs, so no step
    compiles one. Rank-local, no collective."""
    weight = next((p for p in model.parameters() if p.is_floating_point()), None)
    activates = weight is not None and weight.device.type == "cuda"
    activates = activates and any(isinstance(module, ReLUSquaredActivation) for module in model.modules())
    if activates:
        # A width that is a multiple of 16, as every expert and shared-expert width the release ships.
        x = torch.randn(WARM_TOKENS, 16, device=weight.device, dtype=weight.dtype, requires_grad=True)
        relu_squared(x).sum().backward()
    layouts = {}
    for mixer in model.modules():
        if isinstance(mixer, nemotron_modeling.NemotronHMamba2Mixer):
            device = mixer.in_proj.weight.device
            if device.type == "cuda" and _takes_fused_scan(mixer, torch.empty(0, device=device), None):
                shape = (mixer.num_heads, mixer.head_dim, mixer.n_groups, mixer.ssm_state_size)
                layouts.setdefault((device, mixer.in_proj.weight.dtype, shape, mixer.conv1d.weight.shape[-1]), mixer)
    for (device, dtype, shape, width), mixer in layouts.items():
        heads, head_dim, groups, state = shape
        inner, conv_dim = heads * head_dim, heads * head_dim + 2 * groups * state
        documents = torch.arange(2, device=device, dtype=torch.int32).repeat_interleave(WARM_TOKENS // 2)[None]
        for seq_idx in (None, documents):
            bounds = {}
            if seq_idx is not None:
                layout = _row_layout(seq_idx)
                bounds = {"cu_seqlens": layout.cu_seqlens, "cu_seqlens_cpu": layout.cu_seqlens_cpu}
            tensors = [
                torch.randn(1, WARM_TOKENS, inner + conv_dim + heads, device=device, dtype=dtype),
                torch.randn(conv_dim, width, device=device, dtype=mixer.conv1d.weight.dtype),
                None if mixer.conv1d.bias is None else torch.zeros(conv_dim, device=device, dtype=dtype),
                torch.zeros(heads, device=device, dtype=mixer.dt_bias.dtype),
                torch.zeros(heads, device=device, dtype=mixer.A_log.dtype),
                torch.ones(heads, device=device, dtype=mixer.D.dtype),
                torch.ones(inner, device=device, dtype=mixer.norm.weight.dtype),
            ]
            for tensor in tensors:
                if tensor is not None:
                    tensor.requires_grad_(True)
            out = mamba_mixer(
                *tensors,
                shape,
                mixer.time_step_limit,
                mixer.norm.group_size,
                mixer.norm.variance_epsilon,
                seq_idx=seq_idx,
                **bounds,
            )
            out.sum().backward()
    if layouts or activates:
        torch.cuda.synchronize()


def _patch_relu_squared() -> None:
    """transformers' relu2, which Nemotron-H's experts and shared expert run, as one kernel each way on CUDA, bit for
    bit the eager form (:mod:`halo.kernels.relu_squared`); in the input's dtype, which under autocast casts the value
    the eager square returns in fp32 to the same number one op early."""

    @functools.wraps(UPSTREAM_RELU_SQUARED_FORWARD)
    def forward(self, input):
        return relu_squared(input) if input.is_cuda else UPSTREAM_RELU_SQUARED_FORWARD(self, input)

    patch_layer_forward(ReLUSquaredActivation, forward)


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = tuple(config.time_step_limit)

    @functools.wraps(original_forward)
    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if not isinstance(self.conv1d, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(self.conv1d).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        if _takes_fused_scan(self, hidden_states, cache):
            return _fused_mixer_forward(self, hidden_states, attention_mask, kwargs)
        return original_forward(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

    mixer_cls.__init__ = __init__
    patch_layer_forward(mixer_cls, forward)


def _patch_gated_norm() -> None:
    """The gated norm as one Triton kernel each way on CUDA, where upstream's runs six fp32 passes over the scan's
    output; the eager form elsewhere and without a gate."""
    norm_cls = nemotron_modeling.NemotronHRMSNormGated
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states, gate=None):
        if gate is None or not hidden_states.is_cuda:
            return original_forward(self, hidden_states, gate)
        return grouped_gated_rms_norm(hidden_states, gate, self.weight, self.group_size, self.variance_epsilon)

    patch_layer_forward(norm_cls, forward)


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check


class _CheckpointPlan:
    """One backbone's adaptive checkpointing. Forward 1 runs every layer checkpointed; forward 2 keeps the last layer
    of each keepable type and measures what keeping one costs against a checkpointed one of its type; forward 3 keeps
    as many of each as the measured peak leaves room for, the least any rank fits, and the set holds from then on."""

    def __init__(self):
        self.forwards = 0
        self.deltas: dict[tuple[str, bool], int] = {}
        self.hooks: list = []

    def before_forward(self, layers: nn.ModuleList, device: torch.device) -> None:
        self.forwards += 1
        typed = {kind: [layer for layer in layers if layer.block_type == kind] for kind in KEEPABLE_BLOCK_TYPES}
        if self.forwards == 2:
            for layers_of_type in typed.values():
                if len(layers_of_type) > 1:
                    layers_of_type[-1].gradient_checkpointing = False
                    self._measure(layers_of_type[-1], kept=True)
                    self._measure(layers_of_type[0], kept=False)
        elif self.forwards == 3:
            self._keep(typed, device)

    def after_forward(self) -> None:
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def _measure(self, layer: nn.Module, kept: bool) -> None:
        """Bytes the layer leaves allocated: its output, plus what autograd saves when it is kept."""
        start = {}
        key = (layer.block_type, kept)
        self.hooks.append(layer.register_forward_pre_hook(lambda *_: start.update(bytes=torch.cuda.memory_allocated())))
        self.hooks.append(
            layer.register_forward_hook(
                lambda *_: self.deltas.__setitem__(key, torch.cuda.memory_allocated() - start["bytes"])
            )
        )

    def _keep(self, typed: dict[str, list[nn.Module]], device: torch.device) -> None:
        room = CHECKPOINT_BUDGET_FRACTION * torch.cuda.get_device_properties(device).total_memory
        room -= torch.cuda.max_memory_allocated(device)
        counts = []
        for kind, layers_of_type in typed.items():
            cost = KEPT_LAYER_MARGIN * max(self.deltas.get((kind, True), 0) - self.deltas.get((kind, False), 0), 1)
            probe = 1 if len(layers_of_type) > 1 else 0
            # The probe's own activations are already inside the measured peak.
            count = min(len(layers_of_type), probe + max(int(room // cost), 0)) if probe else 0
            room -= (count - probe) * cost
            counts.append(count)
        agreed = combine_across_ranks(
            counts, lambda every: [min(column) for column in zip(*every, strict=True)], what="kept layer counts"
        )
        for layers_of_type, count in zip(typed.values(), agreed, strict=True):
            for index, layer in enumerate(layers_of_type):
                layer.gradient_checkpointing = index >= len(layers_of_type) - count
        if is_global_main_process():
            kept = dict(zip(typed, agreed, strict=True))
            logger.info(f"Adaptive checkpointing keeps {kept} of {({k: len(v) for k, v in typed.items()})} layers")


def _checkpoint_plan(backbone: nn.Module, layers: nn.ModuleList) -> _CheckpointPlan | None:
    """The backbone's plan when it trains on CUDA with every layer of the model checkpointed at its first forward;
    ``None`` elsewhere, and under ``HALO_ADAPTIVE_CHECKPOINTING=0``."""
    plan = backbone.__dict__.get("_halo_checkpoint_plan")
    if plan is not None:
        return plan
    eligible = (
        env_flag("HALO_ADAPTIVE_CHECKPOINTING", True)
        and backbone.training
        and torch.is_grad_enabled()
        and len(layers) == backbone.config.num_hidden_layers
        and all(layer.gradient_checkpointing for layer in layers)
        and next(backbone.parameters()).is_cuda
    )
    if not eligible:
        return None
    backbone.__dict__["_halo_checkpoint_plan"] = plan = _CheckpointPlan()
    return plan


def _patch_backbone_forward() -> None:
    """Adaptive checkpointing around Nemotron-H's backbone forward (:class:`_CheckpointPlan`): with the row's
    ``gradient_checkpointing`` on, attention and MoE layers that fit in memory run their forward once instead of
    twice. Every rank runs its backbone's forwards in step, so the plan's one collective matches across ranks."""
    backbone_cls = nemotron_modeling.NemotronHModel
    original_forward = backbone_cls.forward

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        plan = _checkpoint_plan(self, self.layers) if self.training and torch.is_grad_enabled() else None
        if plan is not None and plan.forwards < 3:
            plan.before_forward(self.layers, next(self.parameters()).device)
        try:
            return original_forward(self, *args, **kwargs)
        finally:
            if plan is not None:
                plan.after_forward()

    patch_layer_forward(backbone_cls, forward)


def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan:
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    verify_upstream_parameters(
        nemotron_modeling.NemotronHRMSNormGated.forward, ("self", "hidden_states", "gate"), patch
    )
    verify_upstream_parameters(ReLUSquaredActivation.forward, ("self", "input"), patch)
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    _patch_mamba_mixer()
    _patch_gated_norm()
    _patch_relu_squared()
    _patch_backbone_forward()
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    register_kernel_warmup(warm_nemotron_h_kernels)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H's Mamba scan onto fla's kernels on CUDA and per group and document elsewhere, its "
            "time-step limit, Radio's lambda1, and PEFT's Mamba target check to admit out_proj"
        )
