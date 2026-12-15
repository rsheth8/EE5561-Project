"""Dec 15 cue ablations (M3E exposure-only, M3F flow-related-only)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hdr.model import build_model, count_params  # noqa: E402

B, H, W = 2, 40, 56
ALL = ["M2", "M3", "M3E", "M3F"]


def inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    feat = torch.rand(B, 3, 6, H, W, generator=g)
    featw = torch.rand(B, 3, 6, H, W, generator=g)
    featw[:, 1] = feat[:, 1]
    cues = torch.rand(B, 2, 4, H, W, generator=g)
    valid = (torch.rand(B, 2, 1, H, W, generator=g) > 0.3).float()
    valid[..., :4] = 0
    cues[:, :, 2:3] = valid
    return feat, featw, cues, valid


def trained(var, seed=1):
    """Random non-zero gate weights so the cue channels actually influence the output."""
    torch.manual_seed(seed)
    m = build_model(var)
    for gate in (m.gate1, m.gate3):
        torch.nn.init.normal_(gate.c2.weight, std=0.05)
    return m.eval()


def test_same_params_and_names():
    ref = build_model("M2")
    for v in ALL:
        m = build_model(v)
        assert count_params(m) == count_params(ref) == 1668357
        assert [n for n, _ in m.named_parameters()] == [n for n, _ in ref.named_parameters()]
        assert list(m.state_dict()) == list(ref.state_dict())


@pytest.mark.parametrize("var,changed,ignored", [
    ("M3E", [0, 1], [2, 3]),   # sees q_ref, q_w; ignores v, r cue channels
    ("M3F", [2, 3], [0, 1]),   # sees v, r; ignores q_ref, q_w
    ("M3", [0, 1, 2, 3], []),
    ("M2", [], [0, 1, 2, 3]),
])
def test_which_cue_channels_matter(var, changed, ignored):
    m = trained(var)
    feat, featw, cues, valid = inputs()
    with torch.no_grad():
        h0, _ = m(feat, featw, cues, valid)
        for ch in range(4):
            c2 = cues.clone()
            c2[:, :, ch] = torch.rand_like(c2[:, :, ch])  # `valid` input itself is left unchanged
            h1, _ = m(feat, featw, c2, valid)
            same = torch.equal(h0, h1)
            if ch in ignored:
                assert same, f"{var} should ignore cue channel {ch}"
            else:
                assert not same, f"{var} should use cue channel {ch}"


@pytest.mark.parametrize("var", ALL)
def test_hard_validity_kept(var):
    m = trained(var)
    feat, featw, cues, valid = inputs()
    with torch.no_grad():
        _, (g1, g3) = m(feat, featw, cues, valid)
    assert (g1[valid[:, 0] == 0] == 0).all() and (g3[valid[:, 1] == 0] == 0).all()
    assert (g1[valid[:, 0] == 1] > 0).all()


def test_m2_m3_unchanged_vs_explicit_modes():
    from hdr.gate import GatedAHDRNet
    feat, featw, cues, valid = inputs()
    for var, kw in (("M2", dict(constant_cues=True)), ("M3", dict(constant_cues=False))):
        a = trained(var)
        b = GatedAHDRNet(**kw).eval()
        b.load_state_dict(a.state_dict())
        with torch.no_grad():
            assert torch.equal(a(feat, featw, cues, valid)[0], b(feat, featw, cues, valid)[0])


def test_gradients_finite_all_modes():
    feat, featw, cues, valid = inputs()
    for var in ALL:
        m = build_model(var)
        h, _ = m(feat, featw, cues, valid)
        h.mean().backward()
        gs = [p.grad for p in m.parameters() if p.grad is not None]
        assert gs and all(torch.isfinite(x).all() for x in gs)


def test_frozen_checkpoint_loads_into_modes():
    ck = Path(__file__).resolve().parent.parent / "release/checkpoints/pilot_M3/20261123-153159/step_050000.pt"
    if not ck.exists():
        pytest.skip("release checkpoint absent")
    sd = torch.load(ck, map_location="cpu", weights_only=False)["model"]
    for var in ALL:
        build_model(var).load_state_dict(sd, strict=True)
