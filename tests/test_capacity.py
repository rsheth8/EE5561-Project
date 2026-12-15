"""M1C capacity control (Dec 15 plan step 6, proposal)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hdr.model import build_model, count_params  # noqa: E402


def test_param_count_within_1pct_of_m2():
    m1c, m2 = count_params(build_model("M1C")), count_params(build_model("M2"))
    assert abs(m1c - m2) / m2 < 0.01


def test_starts_as_m1_and_adapter_trains():
    torch.manual_seed(0)
    m1c = build_model("M1C")
    m1 = build_model("M1")
    m1.enc.load_state_dict(m1c.enc.state_dict())
    m1.merge.load_state_dict(m1c.merge.state_dict())
    x = torch.rand(2, 3, 6, 40, 56)
    with torch.no_grad():
        assert torch.equal(m1c(x), m1(x))
    opt = torch.optim.Adam(m1c.parameters(), 1e-3)
    for _ in range(2):
        opt.zero_grad()
        (m1c(x) - 0.3).abs().mean().backward()
        opt.step()
    opt.zero_grad()
    (m1c(x) - 0.3).abs().mean().backward()
    for a in (m1c.adapt1, m1c.adapt3):
        for p in a.parameters():
            assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    with torch.no_grad():
        assert not torch.equal(m1c(x), m1(x))
