"""Stand-ins for the three modules v5/model/mtp.py imports and this review repository does not contain (v5.model.block, v5.model.rope, v5.model.gsa).
Written from how mtp.py calls them (interface only: SwiGLUMLP(d, h, down_std), RotaryEmbedding(head_dim, base).tables/.apply, use_sdpa(x)); they are NOT Team 12's code.
`install(use_sdpa=True)` puts them in sys.modules; `STATE["sdpa"]` switches the attention path of mtp.py between SDPA and the explicit einsum path."""
import sys
import types

import torch
import torch.nn.functional as F
from torch import nn

STATE = {"sdpa": True}


class SwiGLUMLP(nn.Module):
    def __init__(self, d, h, down_std=0.02):
        super().__init__()
        self.g, self.u, self.d = nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False), nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.d(F.silu(self.g(x)) * self.u(x))


class RotaryEmbedding(nn.Module):
    def __init__(self, hd, base=10000.0):
        super().__init__()
        self.hd, self.base = hd, base

    def tables(self, T, device):
        inv = 1.0 / (self.base ** (torch.arange(0, self.hd, 2, device=device).float() / self.hd))
        f = torch.outer(torch.arange(T, device=device).float(), inv)
        return f.cos(), f.sin()

    def apply(self, x, cos, sin):
        x1, x2 = x[..., ::2], x[..., 1::2]
        c, s = cos[None, :, None, :], sin[None, :, None, :]
        return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


def install():
    for name, attrs in (("block", {"SwiGLUMLP": SwiGLUMLP}), ("rope", {"RotaryEmbedding": RotaryEmbedding}), ("gsa", {"use_sdpa": lambda x: STATE["sdpa"]})):
        m = types.ModuleType(f"v5.model.{name}")
        m.__dict__.update(attrs)
        sys.modules[f"v5.model.{name}"] = m
