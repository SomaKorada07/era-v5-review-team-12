"""CPU gates for v5/model/norms.py (no GPU, no lab files).  Run: PYTHONPATH=. python -m pytest -q tests/gates/test_norms_gate.py"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v5.model import norms  # noqa: E402

torch.manual_seed(0)


def ref64(n, x):
    xf = x.double()
    return n.weight.double() * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + n.eps))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_rmsnorm_keeps_the_input_dtype_and_matches_float64(dtype):
    n = norms.RMSNorm(256)
    n.weight.data = torch.rand(256) * 2 + 0.5                       # a fp32 gain under a bf16/fp16 input must not promote the activation
    n.weight.requires_grad_(False)
    x = (torch.randn(64, 256) * 2).to(dtype)
    y = n(x)
    assert y.dtype == dtype and y.shape == x.shape
    tol = {torch.float32: 1e-5, torch.bfloat16: 3e-2, torch.float16: 5e-3}[dtype]
    assert float((y.double() - ref64(n, x)).abs().max()) < tol * 4


def test_rmsnorm_zero_and_tiny_inputs_are_finite_with_eps_1e12():
    n = norms.RMSNorm(32, eps=1e-12)
    n.weight.requires_grad_(False)
    assert torch.isfinite(n(torch.zeros(3, 32))).all() and float(n(torch.zeros(3, 32)).abs().max()) == 0.0
    assert torch.isfinite(n(torch.full((3, 32), 1e-9))).all()
    assert torch.isfinite(n(torch.full((3, 32), 3e4, dtype=torch.float16))).all()      # fp16 squares overflow only if the statistic were fp16


def test_set_norm_eps_reaches_every_norm_and_counts_them():
    m = torch.nn.Sequential(norms.RMSNorm(8), torch.nn.LayerNorm(8), norms.RMSNormSwishGate(8), torch.nn.Linear(8, 8))
    assert norms.set_norm_eps(m, 1e-12) == 3                          # the RMSNorm, the LayerNorm and the RMSNorm inside the gate; the gate wrapper and the Linear are not counted
    assert m[0].eps == 1e-12 and m[1].eps == 1e-12 and m[2].norm.eps == 1e-12


def test_set_rn_eps_is_process_global_and_resets():
    norms.set_rn_eps(1e-12); assert norms.RN_EPS[0] == 1e-12
    norms.set_rn_eps(None); assert norms.RN_EPS[0] is None


def test_swish_gate_puts_the_activation_on_the_gate():
    """Gated DeltaNet output gate (Qwen3-Next `Qwen3NextRMSNormGated`): RMSNorm(x) * silu(g), NOT g * silu(RMSNorm(x))."""
    g = norms.RMSNormSwishGate(64)
    x, gate = torch.randn(4, 7, 64), torch.randn(4, 7, 64)
    out = g(x, gate)
    assert torch.allclose(out, g.norm(x) * F.silu(gate), atol=1e-6)
    assert not torch.allclose(out, gate * F.silu(g.norm(x)), atol=1e-3)      # the other reading differs by order 1


def test_swish_gate_dtype_and_zero_gate():
    g = norms.RMSNormSwishGate(32)
    xb, gb = torch.randn(2, 5, 32).bfloat16(), torch.randn(2, 5, 32).bfloat16()
    assert g(xb, gb).dtype == torch.bfloat16
    assert float(g(torch.randn(2, 5, 32), torch.zeros(2, 5, 32)).abs().max()) == 0.0   # silu(0) = 0: a closed gate gives zero output
