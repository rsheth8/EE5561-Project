"""M1C: aligned-input M1 with a residual feature adapter (Dec 15 plan step 6, PROPOSAL).

Purpose: a capacity control for M1 vs M2. M2 adds two gates (227,074 parameters) on top of
the M0/M1 backbone (1,441,283). M1C adds, for each non-reference aligned branch i in {1, 3},

    Z_i = Z_i^w + Conv3x3(h->64)(LeakyReLU(Conv3x3(128->h)(cat(Z_2, Z_i^w))))

with h = 66, so its parameter count is as close as practical to M2's 1,668,357 (see
CAPACITY_NOTE). Inputs are the aligned frames only, exactly as M1; there is no original
path and no cue input. The last adapter conv is zero-initialised (mirrors the gate's
initialisation), so M1C starts as M1; its gradients are nonzero after the first update
(tests/test_capacity.py checks this on a real batch). All added parameters feed the output.

This design is a proposal by Zijian's side for the team to agree on; results are exploratory
(one seed) and do not isolate every design choice or equalise compute.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import Encoder, MergeNet

HIDDEN = 66


class Adapter(nn.Module):
    def __init__(self, ch: int = 64, hidden: int = HIDDEN):
        super().__init__()
        self.c1 = nn.Conv2d(2 * ch, hidden, 3, padding=1)
        self.c2 = nn.Conv2d(hidden, ch, 3, padding=1)
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, z2, zw):
        return zw + self.c2(F.leaky_relu(self.c1(torch.cat([z2, zw], 1)), 0.2))


class AdaptedAHDRNet(nn.Module):
    def __init__(self, ch: int = 64, hidden: int = HIDDEN, **kw):
        super().__init__()
        self.enc = Encoder(6, ch)
        self.adapt1 = Adapter(ch, hidden)
        self.adapt3 = Adapter(ch, hidden)
        self.merge = MergeNet(ch=ch, **kw)

    def forward(self, x):
        """x: [B,3,6,H,W] aligned features (x[:,1] is the reference)."""
        z2 = self.enc(x[:, 1])
        z1 = self.adapt1(z2, self.enc(x[:, 0]))
        z3 = self.adapt3(z2, self.enc(x[:, 2]))
        return self.merge(z1, z2, z3)
