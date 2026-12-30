"""Shortlist, dense probabilities, input gradients, ties and parameter budget."""

import math
import numpy as np
import pytest
import torch
from equisymbol import third_coordinate as cr, paired_type as pair, visual_grid as g
from research.paired_type import loss


def explicit(w, h):
    r = w.layer(h)
    a, b = r.split([127, 63], -1)
    x = (a @ w.u.T).log_softmax(-1)
    y = (b @ w.v.T).log_softmax(-1)
    log_f = (1 + 31 * (w.contrast(h) @ w.u.T - math.log(31)).sigmoid()).log()
    i = torch.arange(128)[:, None]
    j = torch.arange(64)[None, :]
    d = i ^ j if w.arm == "cross" else (i + 0 * j)
    un = x[..., None] + y[..., None, :] + log_f[..., d]
    return un.flatten(-2).log_softmax(-1)


@pytest.mark.parametrize("arm", ["row", "cross"])
def test_whole_grid_gradients(arm):
    torch.manual_seed(1923)
    w = cr.Coordinate(arm, dim=7).double()
    with torch.no_grad():
        w.contrast.weight.normal_(std=0.79)
    h = torch.randn(3, 4, 7, dtype=torch.double, requires_grad=True)
    ids = torch.randint(0, g.N, (3, 4, 9))
    ids[..., 0] = 0
    ids[..., 1] = g.N - 1
    ids[..., 2] = ids[..., 1]
    ref = explicit(w, h)
    a = w.chosen(h, ids)
    b = ref.gather(-1, ids)
    assert torch.equal(a, w.dense(h).gather(-1, ids))
    torch.testing.assert_close(w.dense(h), ref, atol=1e-12, rtol=1e-12)
    grad = torch.randn_like(a)
    params = [h, *w.parameters()]
    for x, y in zip(
        torch.autograd.grad(a, params, grad),
        torch.autograd.grad(b, params, grad),
        strict=True,
    ):
        torch.testing.assert_close(x, y, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("arm", ["row", "cross"])
def test_ctc_and_first_maximum(arm):
    torch.manual_seed(1234)
    w = cr.Coordinate(arm, dim=9).double()
    with torch.no_grad():
        w.contrast.bias.normal_()
    h = torch.randn(2, 9, 9, dtype=torch.double, requires_grad=True)
    r = torch.randn(2, 9, g.EXT + 1, dtype=torch.double)
    r[1, :4, -1] += 15
    coarse = r.log_softmax(-1)
    ref = explicit(w, h)
    full = torch.cat((coarse[..., :-1], coarse[..., -1:] + ref), -1)
    top, label = pair.joint_choice(coarse, h, w)
    assert torch.equal(label, full.argmax(-1))
    assert torch.any(label >= g.EXT) and torch.any(label < g.EXT)
    torch.testing.assert_close(top, full.amax(-1))
    code = loss.encode(
        np.array([[4, g.SIZE - 1, g.SIZE - 1, 3, g.EXT], [2, 3, 1, 0, 0]]), "cpu"
    )
    scores = loss.relevant(coarse, h, w, code)
    dense = full.gather(-1, code.slots.clamp_min(0)[:, None, :].expand(-1, 9, -1))
    mask = (code.slots >= 0)[:, None, :].expand_as(scores)
    torch.testing.assert_close(scores[mask], dense[mask])
    # A gate tie cannot win against a literal, regardless of the refinement.
    top, label = pair.joint_choice(torch.zeros_like(coarse), h, w)
    assert not label.any() and not top.any()


def test_evidence_shares_exactly_one_axis():
    H = cr.signs(128).to(torch.int64)
    assert torch.equal(H.T @ H, 128 * torch.eye(128, dtype=torch.long))
    i = torch.arange(128)[:, None]
    j = torch.arange(64)[None, :]
    assert torch.equal(H[i ^ j], H[i] * H[j])
    # Every rectangle has two diagonals with disjoint extra-address sets.
    for r in range(1, 128):
        for c in range(1, 64):
            assert not ({0, r ^ c} & {r, c})


def test_initial_gate_and_budget():
    torch.manual_seed(777)
    eye = pair.Eye("pair")
    x = torch.randn(3, 14, pair.enc.DIM)

    def n(m):
        return sum(p.numel() for p in m.parameters())

    assert n(eye) == 2019774
    for arm in ("cross", "row"):
        moved = cr.Eye(arm)
        missing, extra = moved.load_state_dict(eye.state_dict(), strict=False)
        assert not extra and len(missing) == 2
        assert n(moved) - n(eye) == 24511
        torch.testing.assert_close(
            moved.refine.dense(x), eye.refine.dense(x), atol=2e-6, rtol=0
        )
        with torch.autocast("cpu", dtype=torch.bfloat16):
            same = moved.refine.dense(x)
            old = eye.refine.dense(x)
            assert torch.equal(same, old)
    with pytest.raises(ValueError):
        cr.signs(17)
