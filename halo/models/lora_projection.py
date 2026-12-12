"""PEFT's LoRA ``Linear`` forward with each vanilla adapter's up-projection, scale and add as one ``addmm`` on CUDA,
which rounds once where PEFT's eager form rounds the product, the scaled product and the sum, and launches one
kernel each way where that form launches three. ``HALO_LORA_ADDMM=0`` keeps PEFT's own forward."""

import functools

import torch
from peft.tuners.lora.layer import Linear

from halo.env import env_flag
from halo.models.gradient_checkpointing import patch_layer_forward

UPSTREAM_LORA_LINEAR_FORWARD = Linear.forward


def _is_plain(tensor: torch.Tensor) -> bool:
    """Not a subclass that dispatches its own ops, such as a sharded parameter, which ``addmm`` cannot mix in."""
    return type(tensor).__torch_dispatch__ is torch.Tensor.__torch_dispatch__


def _takes_addmm(layer: Linear, x: torch.Tensor, args: tuple, kwargs: dict) -> bool:
    """PEFT's plain path on CUDA: adapters on and unmerged, no per-call options, every active adapter vanilla."""
    return (
        x.is_cuda
        and not args
        and not kwargs
        and not layer.disable_adapters
        and not layer.merged
        and not any(adapter in layer.lora_variant for adapter in layer.active_adapters)
    )


@functools.wraps(UPSTREAM_LORA_LINEAR_FORWARD)
def _lora_linear_forward(self, x, *args, **kwargs):
    if not _takes_addmm(self, x, args, kwargs):
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    self._check_forward_args(x)
    result = self.base_layer(x)
    result_dtype = result.dtype
    for adapter in self.active_adapters:
        if adapter not in self.lora_A:
            continue
        lora_a, lora_b = self.lora_A[adapter], self.lora_B[adapter]
        hidden = lora_a(self.lora_dropout[adapter](self._cast_input_dtype(x, lora_a.weight.dtype)))
        weight = lora_b.weight
        plain = _is_plain(weight) and _is_plain(hidden) and _is_plain(result)
        if lora_b.bias is not None or not plain or not result.dtype == hidden.dtype == weight.dtype:
            result = result + lora_b(hidden) * self.scaling[adapter]
            continue
        flat = torch.addmm(
            result.reshape(-1, result.shape[-1]), hidden.reshape(-1, hidden.shape[-1]), weight.t(),
            alpha=self.scaling[adapter],
        )  # fmt: skip
        result = flat.view(result.shape)
    return result.to(result_dtype)


def patch_lora_linear_forward() -> None:
    """Idempotent; a no-op under ``HALO_LORA_ADDMM=0``. Any other path (a disabled, merged or variant adapter, a
    biased or sharded up-projection, mixed dtypes, a mixed batch, CPU) runs PEFT's own forward."""
    if env_flag("HALO_LORA_ADDMM", True) and Linear.forward is UPSTREAM_LORA_LINEAR_FORWARD:
        patch_layer_forward(Linear, _lora_linear_forward)
