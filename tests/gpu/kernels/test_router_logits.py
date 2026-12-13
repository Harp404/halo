#!/usr/bin/env python
"""The router's logits on the tensor cores (``tf32x3``) against ``F.linear`` on fp32 operands, the path they replace:
output and weight gradient no further from an fp64 copy, input gradient bit for bit, the same top-k experts, over bf16
and fp32 weights and a token count no tile divides; and after Nemotron-H's load warm-up a step compiles nothing."""

import torch
import torch.nn.functional as F
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels import router_logits as router_module
from halo.kernels.router_logits import router_logits
from halo.models.families.nemotron_h import warm_nemotron_h_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import NEMOTRON_H_RELEASE_TEXT_CONFIG
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

# Lightning's router: 2,688 wide, 128 experts, 6 per token.
_HIDDEN, _EXPERTS, _TOP_K = 2688, 128, 6
# The kernel against F.linear, each measured from the fp64 copy: it may add no more than this share of error, past an
# allowance for both sitting at fp32's own rounding, where the order of a 2,688-long sum decides which is nearer: with a
# bf16 weight at 1,000 tokens the logits measured 1.75e-7 against F.linear's 1.38e-7.
_NO_WORSE = 1.05
_FP32_SUM_ORDER = 1e-7


def _results(logits_of, x, weight, grad):
    leaves = [x.clone().requires_grad_(True), weight.clone().requires_grad_(True)]
    out = logits_of(*leaves)
    out.backward(grad)
    return [out.detach(), leaves[0].grad, leaves[1].grad]


def test_no_less_exact_than_the_fp32_linear(tokens: int, weight_dtype: torch.dtype) -> None:
    generator = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(tokens, _HIDDEN, generator=generator, device="cuda").bfloat16()
    weight = (0.02 * torch.randn(_EXPERTS, _HIDDEN, generator=generator, device="cuda")).to(weight_dtype)
    grad = torch.randn(tokens, _EXPERTS, generator=generator, device="cuda")
    want = _results(lambda a, b: a @ b.t(), x.double(), weight.double(), grad.double())
    theirs = _results(lambda a, b: F.linear(a.float(), b.float()), x, weight, grad)
    ours = _results(router_logits, x, weight, grad)
    for name, mine, other, expected in zip(("logits", "x", "weight"), ours, theirs, want, strict=True):
        assert mine.dtype == other.dtype, (name, mine.dtype, other.dtype)
        error, bar = fro_rel_err(mine.double(), expected), fro_rel_err(other.double(), expected)
        log(f"  router {tokens} tokens {weight_dtype} {name}: ours {error:.2e}, F.linear {bar:.2e}")
        assert error <= _NO_WORSE * bar + _FP32_SUM_ORDER, (name, error, bar)
    assert torch.equal(ours[1], theirs[1]), "the input's gradient is F.linear's own matmul"
    picks = [torch.topk(logits.sigmoid(), _TOP_K, dim=-1).indices.sort(-1).values for logits in (ours[0], theirs[0])]
    assert torch.equal(*picks), "a token picked other experts"


def test_the_load_warmup_leaves_the_router_nothing_to_compile() -> None:
    config = NemotronHConfig(**NEMOTRON_H_RELEASE_TEXT_CONFIG)
    model = torch.nn.Sequential(nemotron_modeling.NemotronHTopkRouter(config)).cuda()
    model.append(torch.nn.Linear(4, 4).cuda().bfloat16())
    warm_nemotron_h_kernels(model)
    tuner = router_module._tf32x3_matmul_kernel
    jit = tuner.fn

    def compiled():
        return len(tuner.cache), sum(len(binder[0]) for binder in jit.device_caches.values())

    before = compiled()
    x = torch.randn(3000, config.hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    router_logits(x, model[0].weight).sum().backward()
    assert compiled() == before, "a step at another token count compiled or tuned the router's kernel"


@gpu_test_main(exact_world_size=1, prefix="router_logits", partial_state=False)
def run(ctx) -> dict:
    torch.set_float32_matmul_precision("highest")
    checks: dict[str, bool] = {}
    for tokens in (8192, 1000):
        for weight_dtype in (torch.float32, torch.bfloat16):
            record_check(
                checks,
                f"no_less_exact_than_the_fp32_linear[{tokens}-{weight_dtype}]",
                lambda tokens=tokens, weight_dtype=weight_dtype: test_no_less_exact_than_the_fp32_linear(
                    tokens, weight_dtype
                ),
            )
    record_check(
        checks, "the_load_warmup_leaves_nothing_to_compile", test_the_load_warmup_leaves_the_router_nothing_to_compile
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
