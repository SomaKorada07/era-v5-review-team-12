"""CPU gates for v5/model/mtp.py.  mtp.py imports three modules that are not in this repository, so the tests install small stand-ins (tests/gates/_mtp_standins.py).
Run: PYTHONPATH=. python -m pytest -q tests/gates/test_mtp_block.py"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import _mtp_standins as st  # noqa: E402

st.install()
from v5.model import mtp  # noqa: E402

torch.manual_seed(0)
D = 32


def attn(window=4):
    return mtp.SlidingWindowGQA(D, 4, 2, 8, window=window)


@pytest.mark.parametrize("T", [0, 1, 6])
def test_mtp_runs_every_depth_for_empty_length_one_and_normal_input(T):
    blk = mtp.MTP(D, n_depths=3, d_ffn=48, n_heads=4, n_kv_heads=2, head_dim=8, window=4)
    outs = blk(torch.randn(2, T, D), torch.randn(2, T + 3, D))
    assert len(outs) == 3 and all(o.shape == (2, T, D) for o in outs)


def test_mtp_refuses_a_too_short_embedding_sequence():
    blk = mtp.MTP(D, n_depths=3, d_ffn=48, n_heads=4, n_kv_heads=2, head_dim=8, window=4)
    with pytest.raises(ValueError, match="emb_all must cover"):
        blk(torch.randn(2, 6, D), torch.randn(2, 8, D))


def test_window_limits_how_far_back_a_position_can_see():
    st.STATE["sdpa"] = False
    a = attn(window=4); x = torch.randn(2, 9, D); x2 = x.clone(); x2[:, 0] += 5.0
    o1, o2 = a(x), a(x2)
    assert torch.allclose(o1[:, 4], o2[:, 4], atol=1e-6)            # position 4 is exactly `window` back from position 0: a window of 4 sees distances 0..3 only
    assert torch.allclose(o1[:, 5], o2[:, 5], atol=1e-6)            # and position 5 is further out
    assert not torch.allclose(o1[:, 3], o2[:, 3], atol=1e-6)        # position 3 is 3 back: the oldest position still inside


def test_attention_never_crosses_documents():
    st.STATE["sdpa"] = False
    a = attn(window=9); x = torch.randn(2, 9, D); x2 = x.clone(); x2[:, 0] += 5.0
    docs = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1, 1]] * 2)
    assert torch.allclose(a(x, None, docs)[:, 4], a(x2, None, docs)[:, 4], atol=1e-6)
    assert not torch.allclose(a(x, None, docs)[:, 2], a(x2, None, docs)[:, 2], atol=1e-6)


def test_sdpa_and_explicit_paths_agree_on_real_positions():
    a = attn(window=4); x = torch.randn(2, 9, D)
    am = torch.ones(2, 9, dtype=torch.bool); am[0, 6:] = False
    docs = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 2, 2]] * 2)
    st.STATE["sdpa"] = True; p = a(x, am, docs)
    st.STATE["sdpa"] = False; q = a(x, am, docs)
    assert torch.allclose(p.masked_select(am.unsqueeze(-1)), q.masked_select(am.unsqueeze(-1)), atol=1e-6)


def test_block_weights_are_shared_across_depths():
    blk = mtp.MTP(D, n_depths=3, d_ffn=48, n_heads=4, n_kv_heads=2, head_dim=8, window=4)
    n_params = sum(p.numel() for p in blk.parameters())
    assert n_params == sum(p.numel() for p in blk.block.parameters())                # one block, not three
    h, e = torch.randn(2, 5, D, requires_grad=True), torch.randn(2, 8, D)
    sum(o.sum() for o in blk(h, e)).backward()
    assert all(p.grad is not None for p in blk.parameters())                         # every shared parameter gets a gradient from the three depths
