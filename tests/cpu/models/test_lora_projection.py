"""The LoRA ``addmm`` patch: idempotent, off under its knob, and PEFT's own forward bit for bit off CUDA."""

from unittest import mock

import pytest
import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear

from halo.models import lora_projection
from halo.models.lora_projection import UPSTREAM_LORA_LINEAR_FORWARD, patch_lora_linear_forward


@pytest.fixture
def stock_forward():
    with mock.patch.object(Linear, "forward", UPSTREAM_LORA_LINEAR_FORWARD):
        yield


def test_the_patch_is_idempotent_and_off_under_its_knob(stock_forward, monkeypatch):
    monkeypatch.setenv("HALO_LORA_ADDMM", "0")
    patch_lora_linear_forward()
    assert Linear.forward is UPSTREAM_LORA_LINEAR_FORWARD
    monkeypatch.delenv("HALO_LORA_ADDMM")
    patch_lora_linear_forward()
    patched = Linear.forward
    assert patched is not UPSTREAM_LORA_LINEAR_FORWARD
    patch_lora_linear_forward()
    assert Linear.forward is patched


def test_off_cuda_the_forward_is_peft_bit_for_bit(stock_forward):
    torch.manual_seed(0)
    base = torch.nn.Sequential(torch.nn.Linear(32, 48), torch.nn.Linear(48, 16))
    model = get_peft_model(base, LoraConfig(r=4, target_modules=["0", "1"], init_lora_weights=False))
    x = torch.randn(8, 32)
    want = model(x)
    with mock.patch.object(Linear, "forward", lora_projection._lora_linear_forward):
        got = model(x)
    assert torch.equal(got, want)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
