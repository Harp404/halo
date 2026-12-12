#!/usr/bin/env python
"""Halo's Triton RMSNorm: its output and both gradients sit no further from an fp64 copy than torch's fused
``F.rms_norm`` does, over widths a power of two and not, row counts its blocks do not divide, bf16 and fp32 weights;
a family whose spec selects it takes it on CUDA, and the load warm-up leaves it nothing to compile."""

import torch
import torch.nn.functional as F
from transformers.models.nemotron_h import modeling_nemotron_h as modeling

from halo.kernels import rms_norm as rms_norm_module
from halo.kernels.rms_norm import rms_norm
from halo.model_loading.liger.fused_modules import triton_rms_norm_forward, warm_triton_rms_norms
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_EPS = 1e-5
# Ours against torch's, each measured from the fp64 copy: ours may add no more than this share of error.
_NO_WORSE = 1.05


def _results(norm, x, weight, grad):
    leaves = [x.clone().requires_grad_(True), weight.clone().requires_grad_(True)]
    out = norm(*leaves)
    out.backward(grad)
    return [out.detach(), leaves[0].grad, leaves[1].grad]


def test_no_less_exact_than_torch(rows: int, width: int, weight_dtype: torch.dtype) -> None:
    generator = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(rows, width, generator=generator, device="cuda").bfloat16()
    weight = (1 + 0.2 * torch.randn(width, generator=generator, device="cuda")).to(weight_dtype)
    grad = torch.randn(rows, width, generator=generator, device="cuda").bfloat16()

    def reference(x, weight):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + _EPS) * weight

    want = _results(reference, x.double(), weight.double(), grad.double())

    def torch_form(x, weight):
        # As Halo's native gemma-mode forward: in fp32 when the weight's dtype is not the activations'.
        if weight.dtype != x.dtype:
            return F.rms_norm(x.float(), (width,), weight.float(), _EPS).type_as(x)
        return F.rms_norm(x, (width,), weight, _EPS)

    theirs = _results(torch_form, x, weight, grad)
    ours = _results(lambda x, weight: rms_norm(x, weight, _EPS), x, weight, grad)
    for name, mine, other, expected in zip(("output", "x", "weight"), ours, theirs, want, strict=True):
        assert mine.dtype == other.dtype, (name, mine.dtype, other.dtype)
        error, bar = fro_rel_err(mine.double(), expected), fro_rel_err(other.double(), expected)
        log(f"  rms_norm {rows}x{width} {weight_dtype} {name}: ours {error:.2e}, torch {bar:.2e}")
        assert error <= _NO_WORSE * bar + 1e-7, (name, error, bar)


def test_the_selected_family_takes_the_kernel_and_its_warmup() -> None:
    """Nemotron-H's spec selects the kernel: its norm runs Halo's forward on CUDA, and after the load warm-up a call
    at the warmed width compiles nothing."""
    norm_cls = modeling.NemotronHRMSNorm
    original = norm_cls.forward
    norm = norm_cls(1000, eps=_EPS).cuda().bfloat16()
    try:
        norm_cls.forward = triton_rms_norm_forward
        warm_triton_rms_norms(torch.nn.Sequential(norm))
        kernels = (rms_norm_module._rms_norm_fwd_kernel, rms_norm_module._rms_norm_bwd_kernel)

        def compiled():
            return [sum(len(binder[0]) for binder in kernel.device_caches.values()) for kernel in kernels]

        before = compiled()
        x = torch.randn(3, 7, 1000, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        norm(x).sum().backward()
        assert compiled() == before, "a step compiled a variant the warm-up did not"
        expected = rms_norm(x.detach(), norm.weight.detach(), _EPS)
        assert torch.equal(norm(x).detach(), expected)
    finally:
        norm_cls.forward = original


@gpu_test_main(exact_world_size=1, prefix="rms_norm", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for rows, width in ((8192, 2688), (1000, 4096), (37, 1000)):
        for weight_dtype in (torch.bfloat16, torch.float32):
            record_check(
                checks,
                f"no_less_exact_than_torch[{rows}x{width}-{weight_dtype}]",
                lambda rows=rows, width=width, weight_dtype=weight_dtype: test_no_less_exact_than_torch(
                    rows, width, weight_dtype
                ),
            )
    record_check(
        checks, "the_selected_family_takes_the_kernel", test_the_selected_family_takes_the_kernel_and_its_warmup
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
