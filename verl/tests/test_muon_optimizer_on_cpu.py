import math
import pytest
import torch

from verl.custom_optimizer.muon import MuonOptimizer, zeropower_via_newtonschulz5


def test_newtonschulz5_default_and_fp32_precision():
    theta = math.pi / 4.0
    rot = torch.tensor(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
        dtype=torch.float32,
    )
    g = rot @ torch.diag(torch.tensor([1.0, 1e-3], dtype=torch.float32)) @ rot.T

    out_default = zeropower_via_newtonschulz5(g, steps=5)
    out_bf16 = zeropower_via_newtonschulz5(g, steps=5, ns_dtype="bfloat16")
    assert out_default.dtype == torch.bfloat16
    assert torch.equal(out_default, out_bf16)

    out_fp32 = zeropower_via_newtonschulz5(g, steps=5, ns_dtype=torch.float32)
    out_fp32_str = zeropower_via_newtonschulz5(g, steps=5, ns_dtype="fp32")
    assert out_fp32.dtype == torch.float32
    assert torch.equal(out_fp32, out_fp32_str)

    # In bf16 the minor singular component collapses much further than in fp32.
    s_bf16 = torch.linalg.svdvals(out_default.float())
    s_fp32 = torch.linalg.svdvals(out_fp32)
    assert s_fp32.min().item() > s_bf16.min().item() * 2.0


def test_newtonschulz5_validation():
    with pytest.raises(ValueError, match="2D tensor"):
        zeropower_via_newtonschulz5(torch.ones(4), steps=5)
    with pytest.raises(ValueError, match="Unsupported ns_dtype"):
        zeropower_via_newtonschulz5(torch.ones(2, 2), steps=5, ns_dtype="int8")


@pytest.mark.parametrize("param_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("ns_dtype", [torch.bfloat16, "float32"])
def test_muon_optimizer_step_with_ns_dtype(param_dtype, ns_dtype):
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(4, 4, dtype=param_dtype))
    b = torch.nn.Parameter(torch.randn(4, dtype=param_dtype))
    opt = MuonOptimizer([w, b], lr=1e-2, ns_steps=5, ns_dtype=ns_dtype)

    loss = (w ** 2).sum() + (b ** 2).sum()
    loss.backward()
    w_before = w.detach().clone()
    b_before = b.detach().clone()
    opt.step()

    assert w.dtype == param_dtype
    assert b.dtype == param_dtype
    assert torch.isfinite(w).all()
    assert torch.isfinite(b).all()
    assert not torch.equal(w.detach(), w_before)
    assert not torch.equal(b.detach(), b_before)
