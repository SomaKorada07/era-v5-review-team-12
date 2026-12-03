"""CPU gates for v5/model/moe.py (no GPU, no lab files).  Run: PYTHONPATH=. python -m pytest -q tests/gates/test_moe_router_dispatch.py"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v5.model import moe  # noqa: E402

torch.manual_seed(0)
D, H, SH, E, K = 48, 32, 24, 8, 3


def cfg(**kw):
    return moe.MoEConfig(d_model=D, d_hidden=H, d_shared_hidden=SH, num_experts=E, top_k=K, bias_update_rate=1e-2, **kw)


def test_router_weights_sum_to_one_come_from_unbiased_scores_and_the_bias_only_changes_the_choice():
    r = moe.MoERouter(cfg())
    r.logit_bias.copy_(torch.randn(E))
    x = torch.randn(3, 11, D)
    idx, w, aux = r(x)
    assert idx.shape == (3, 11, K) and bool((idx.sort(-1).values.diff(dim=-1) > 0).all())          # K distinct experts per token
    assert torch.allclose(w.sum(-1), torch.ones(3, 11), atol=1e-6)
    sel = torch.sigmoid(F.linear(x, r.gate.weight)).gather(-1, idx)
    assert torch.allclose(w, sel / sel.sum(-1, keepdim=True), atol=1e-6)                             # gate values from the UNBIASED scores
    r2 = moe.MoERouter(cfg()); r2.load_state_dict(r.state_dict()); r2.logit_bias.zero_()
    assert not torch.equal(r2(x)[0], idx)                                                            # the bias does change the selection


@pytest.mark.parametrize("T", [0, 1])
def test_empty_and_length_one_inputs(T):
    ffn = moe.MoEFFN(cfg()).train()
    y, aux = ffn(torch.randn(2, T, D))
    assert y.shape == (2, T, D) and aux.shape == () and torch.isfinite(y).all() and torch.isfinite(aux)
    idx, w, a = ffn.router(torch.randn(2, T, D))
    assert idx.shape == (2, T, K) and w.shape == (2, T, K)


def test_an_empty_batch_leaves_the_statistics_untouched():
    r = moe.MoERouter(cfg()).train()
    r(torch.randn(2, 5, D)); before = float(r._acc_assign)
    r(torch.randn(2, 0, D))
    assert float(r._acc_assign) == before


def test_keep_mask_excludes_masked_positions_from_the_counts():
    r = moe.MoERouter(cfg()).train()
    keep = torch.ones(3, 11, dtype=torch.bool); keep[:, 6:] = False
    r(torch.randn(3, 11, D), keep)
    assert float(r._acc_assign) == 3 * 6 * K and abs(float(r._acc_load.sum()) - 3 * 6 * K) < 1e-9


def test_update_balance_moves_the_bias_against_over_loaded_experts_and_clears_the_counters():
    r = moe.MoERouter(cfg()).train(); r.logit_bias.zero_()
    r._acc_load.copy_(torch.tensor([60., 10, 10, 10, 5, 5, 0, 0])); r._acc_assign.fill_(100.)
    frac = r.update_balance()
    assert float(r.logit_bias[0]) < 0 and float(r.logit_bias[6]) > 0 and float(r.logit_bias[7]) > 0
    assert torch.allclose(frac.sum(), torch.tensor(1.0)) and float(r._acc_load.sum()) == 0 and float(r._acc_assign) == 0
    before = r.logit_bias.clone(); r.update_balance()                                                 # nothing counted: no change
    assert torch.equal(r.logit_bias, before)


@pytest.mark.parametrize("conv", [lambda m: m.to(torch.bfloat16), lambda m: m.half()])
def test_buffer_dtype_guard_survives_a_model_cast(conv):
    r = conv(moe.MoEFFN(cfg())).router
    assert r.logit_bias.dtype == torch.float32 and r._ema_usage.dtype == torch.float32
    assert r._acc_load.dtype == torch.float64 and r._acc_assign.dtype == torch.float64


def test_recompute_context_counts_the_statistics_once():
    r = moe.MoERouter(cfg()).train(); x = torch.randn(2, 6, D)
    r(x); a = float(r._acc_assign)
    with moe.recompute_context():
        r(x)
    assert float(r._acc_assign) == a
    r(x); assert float(r._acc_assign) == 2 * a                                                        # and counts again outside it


def _pair():
    def build(mode):
        torch.manual_seed(1); return moe.MoEFFN(cfg(dispatch=mode)).train()
    g, t = build("grouped"), build("torch"); t.load_state_dict(g.state_dict()); return g, t


def test_grouped_and_per_expert_dispatch_agree_in_output_and_every_gradient():
    g, t = _pair(); x = torch.randn(3, 11, D)
    xg, xt = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    yg, _ = g(xg); yt, _ = t(xt)
    (yg ** 2).sum().backward(); (yt ** 2).sum().backward()
    assert torch.allclose(yg, yt, atol=1e-6) and torch.allclose(xg.grad, xt.grad, atol=1e-6)
    for (n, a), (_, b) in zip(g.named_parameters(), t.named_parameters()):
        assert a.grad is not None and torch.allclose(a.grad, b.grad, atol=1e-6, rtol=1e-4), n
    assert float(g.router.gate.weight.grad.abs().sum()) > 0                                           # the router is trained (through the gate weights and the injected balance loss)


def test_the_forward_is_deterministic_and_dispatch_combine_are_inverse_permutations():
    g, _ = _pair(); x = torch.randn(3, 11, D)
    assert torch.equal(g(x)[0], g(x)[0])
    N = 40; order = torch.randperm(N * K); flat = torch.randn(N, D)
    rows = moe.dispatch_rows(flat, K, order)
    assert torch.equal(rows, flat.repeat_interleave(K, 0)[order])
    assert torch.allclose(moe.combine_rows(rows, order, N, K), flat * K, atol=1e-5)                   # K copies of each token summed back


def test_grouped_gemm_ref_matches_a_loop_and_handles_empty_groups_and_empty_input():
    b = torch.randn(4, 6, 5); a = torch.randn(9, 6); offs = torch.tensor([0, 3, 3, 9, 9])           # experts 1 and 3 get no rows
    out = moe.grouped_gemm_ref(a, b, offs, 9)
    want = torch.cat([a[0:3] @ b[0], a[3:9] @ b[2]], 0)
    assert out.shape == (9, 5) and torch.allclose(out, want, atol=1e-6)
    assert moe.grouped_gemm_ref(torch.zeros(0, 6), b, torch.zeros(5, dtype=torch.long), 0).shape == (0, 5)


def test_the_balance_loss_gradient_is_injected_with_the_scale_the_trainer_sets():
    ffn = moe.MoEFFN(cfg()).train(); x = torch.randn(2, 6, D)
    moe.AUX_GRAD_SCALE[0] = 1.0
    ffn.zero_grad(); y, aux = ffn(x); y.sum().backward(); g1 = ffn.router.gate.weight.grad.clone()
    moe.AUX_GRAD_SCALE[0] = 0.0
    try:
        ffn.zero_grad(); y, aux = ffn(x); y.sum().backward(); g0 = ffn.router.gate.weight.grad.clone()
    finally:
        moe.AUX_GRAD_SCALE[0] = 1.0
    assert not torch.allclose(g1, g0)                                                                  # the aux term reaches the router, and 1/accum scales it
    assert not aux.requires_grad                                                                       # returned for logging only
