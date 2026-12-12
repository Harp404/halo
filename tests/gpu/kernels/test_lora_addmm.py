#!/usr/bin/env python
"""PEFT's LoRA ``Linear`` through one ``addmm`` per adapter: the fused path runs, its output and every gradient sit no
further from an fp64 copy than PEFT's eager form does, in bf16 and fp32, with dropout drawing the same masks; every
path it leaves to PEFT (disabled, merged, LoRA bias, DoRA, a mixed batch) is PEFT's bit for bit."""

import copy
from unittest import mock

import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear

from halo.models import lora_projection
from halo.models.lora_projection import UPSTREAM_LORA_LINEAR_FORWARD, patch_lora_linear_forward
from tests.common.harness import gpu_test_main, record_check

_TOKENS, _IN, _HIDDEN, _OUT = 4096, 768, 1536, 640
# Fused against eager, each measured from the fp64 copy: the fused path may add no more than this share of error.
_NO_WORSE = 1.05


def _model(dtype: torch.dtype, **lora) -> torch.nn.Module:
    torch.manual_seed(0)
    base = torch.nn.Sequential(torch.nn.Linear(_IN, _HIDDEN), torch.nn.GELU(), torch.nn.Linear(_HIDDEN, _OUT))
    config = LoraConfig(r=16, lora_alpha=32, target_modules=["0", "2"], init_lora_weights=False, **lora)
    return get_peft_model(base, config).to(device="cuda", dtype=dtype)


def _results(model: torch.nn.Module, x: torch.Tensor, forward, **kwargs) -> dict[str, torch.Tensor]:
    model.zero_grad(set_to_none=True)
    leaf = x.detach().clone().requires_grad_(True)
    with mock.patch.object(Linear, "forward", forward):
        torch.manual_seed(1)
        out = model(leaf, **kwargs)
    out.float().square().mean().backward()
    grads = {name: p.grad.double() for name, p in model.named_parameters() if p.grad is not None}
    return {"out": out.detach().double(), "dx": leaf.grad.double()} | grads


def _relative(got: torch.Tensor, want: torch.Tensor) -> float:
    return ((got - want).norm() / want.norm().clamp_min(1e-30)).item()


def test_the_fused_path_is_no_less_exact_than_peft(dtype: torch.dtype, dropout: float) -> None:
    model = _model(dtype, lora_dropout=dropout)
    exact = copy.deepcopy(model).double()
    x = torch.randn(_TOKENS, _IN, device="cuda", dtype=dtype)
    with mock.patch.object(torch, "addmm", wraps=torch.addmm) as addmm:
        fused = _results(model, x, lora_projection._lora_linear_forward)
    assert addmm.call_count == 2, "premise: each adapted layer took the addmm"
    eager = _results(model, x, UPSTREAM_LORA_LINEAR_FORWARD)
    reference = _results(exact, x.double(), UPSTREAM_LORA_LINEAR_FORWARD)
    for name, want in reference.items():
        fused_error, eager_error = _relative(fused[name], want), _relative(eager[name], want)
        assert fused_error <= eager_error * _NO_WORSE + 1e-12, (name, fused_error, eager_error)


def test_every_path_left_to_peft_is_peft_bit_for_bit() -> None:
    x = torch.randn(_TOKENS, _IN, device="cuda", dtype=torch.bfloat16)
    cases = {
        "lora_bias": (_model(torch.bfloat16, lora_bias=True), {}),
        "dora": (_model(torch.bfloat16, use_dora=True), {}),
        "mixed_batch": (_model(torch.bfloat16), {"adapter_names": ["default", "__base__"]}),
    }
    # PEFT takes a mixed batch only in eval mode.
    cases["mixed_batch"][0].eval()
    disabled, merged = _model(torch.bfloat16), _model(torch.bfloat16)
    disabled.base_model.disable_adapter_layers()
    merged.base_model.merge_adapter()
    cases |= {"disabled": (disabled, {}), "merged": (merged, {})}
    for name, (model, kwargs) in cases.items():
        x_in = x.view(2, _TOKENS // 2, _IN) if "adapter_names" in kwargs else x
        ours = _results(model, x_in, lora_projection._lora_linear_forward, **kwargs)
        theirs = _results(model, x_in, UPSTREAM_LORA_LINEAR_FORWARD, **kwargs)
        for key in theirs:
            assert torch.equal(ours[key], theirs[key]), (name, key)


@gpu_test_main(exact_world_size=1, prefix="lora_addmm", partial_state=False)
def run(ctx) -> dict:
    torch.backends.cuda.matmul.allow_tf32 = False
    patch_lora_linear_forward()
    checks: dict[str, bool] = {}
    for dtype in (torch.bfloat16, torch.float32):
        for dropout in (0.0, 0.1):
            record_check(
                checks,
                f"no_less_exact_than_peft[{dtype}-dropout={dropout}]",
                lambda dtype=dtype, dropout=dropout: test_the_fused_path_is_no_less_exact_than_peft(dtype, dropout),
            )
    record_check(checks, "paths_left_to_peft_are_peft", test_every_path_left_to_peft_is_peft_bit_for_bit)
    return {"checks": checks}


if __name__ == "__main__":
    run()
