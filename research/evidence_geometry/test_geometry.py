"""Small exhaustive checks of the learning signal. No pretrained files."""

import pytest
import torch
from equisymbol.evidence_reader import EvidenceReader
from equisymbol.phrase_reader import Reader
from research.visual_phrases.test_reader import fixture
from . import geometry as g
from .learning import Run


def dense(delta, h):
    b, t, w = delta.shape
    locations = torch.arange(t)[:, None] + torch.arange(w)
    # Include exactly the same padding convention as for an impossible span.
    zeros = delta.new_zeros(b, t, t + w)
    mass = zeros.scatter(2, locations[None].expand(b, -1, -1), delta)[:, :, :t]
    return (
        torch.einsum("bij,bic->bc", mass, h),
        torch.einsum("bij,bjc->bc", mass, h),
        torch.einsum("bij,bic,bjd->bcd", mass, h, h),
    )


@pytest.mark.parametrize("t,w", [(1, 1), (4, 7), (8, 3), (96, 96), (101, 96), (241, 96), (960, 96)])
def test_skew_matches_dense_and_gradients(t, w):
    torch.manual_seed(9037)
    h = torch.randn(2, t, 7, dtype=torch.float64, requires_grad=True)
    d = torch.randn(2, t, w, dtype=h.dtype, requires_grad=True)
    illegal = torch.arange(t)[:, None] + torch.arange(w) >= t
    delta = d.masked_fill(illegal[None], 0)

    def result(fn):
        values = fn(delta, h)
        deriv = torch.autograd.grad(sum((v.square()).sum() for v in values), (h, d), retain_graph=True)
        return values + deriv

    for a, b in zip(result(g.moments), result(dense), strict=True):
        torch.testing.assert_close(a, b, atol=2e-8, rtol=1e-11)


def test_same_endpoint_marginals_different_pairing():
    # [0,2] [1,3] instead of [0,3] [1,2]. Both laws have the very same
    # starts, ends, expected length and total probability.
    d = torch.zeros(1, 4, 4)
    d[0, 0, 2] = d[0, 1, 2] = 0.5
    d[0, 0, 3] = d[0, 1, 1] = -0.5
    a, b, c = g.moments(d, torch.eye(4)[None])
    assert a.count_nonzero() == b.count_nonzero() == 0
    assert c.square().sum() == 1
    flat = g.moments(d, torch.ones(1, 4, 8))
    assert all(torch.count_nonzero(x) == 0 for x in flat)


def test_teacher_cannot_receive_a_gradient():
    h = torch.randn(1, 5, 5, requires_grad=True)
    sizes = torch.tensor([[1, 3]])
    a = g.centered(h, sizes)
    r = g.centered(h, sizes, True)
    assert not a.requires_grad and not r.requires_grad
    assert (a[:, [0, 4]] == 0).all()
    assert torch.equal(r[:, 1:4], a[:, [2, 3, 1]])
    mask = torch.arange(5)[None, :] + torch.arange(5)[:, None] >= 4
    mask[0] = True
    x = torch.randn(1, 5, 5, requires_grad=True)
    y = torch.randn(1, 5, 5, requires_grad=True)
    s = x.masked_fill(mask, -torch.inf).flatten(1)
    t = y.masked_fill(mask, -torch.inf).flatten(1)
    dist = g.discrepancy(s, t, a, 5)
    kl = g.divergence(s, t)
    assert (kl > 0).all() and (dist > 0).all()
    assert g.discrepancy(t, t, a, 5).item() == 0 and g.divergence(t, t).item() == 0
    (dist + kl).sum().backward()
    assert y.grad is None and h.grad is None
    assert x.grad.isfinite().all() and x.grad[:, mask].count_nonzero() == 0 and x.grad.norm() > 0


def test_whole_run_mask_and_resume():
    original = fixture()
    rng = torch.Generator().manual_seed(9326)
    for _ in range(64):
        state = rng.get_state()
        a, n, c = g.conceal(original, rng)
        if n:
            b, nb, cb = g.conceal(original, torch.Generator().set_state(state))
            assert nb == n and cb == c
            assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
            hidden = (a.words == g.MASK).gather(1, original.marks)
            assert hidden.sum() == c
            assert not (hidden & ~g.passage(a.sizes, a.marks.size(1))).any()
            assert a.layout[hidden].count_nonzero() == a.optics[hidden].count_nonzero() == 0
            assert torch.equal(a.optics[~hidden], original.optics[~hidden])
            break
    else:
        raise AssertionError("No covered items")


def test_start_and_deploy_match():
    torch.manual_seed(1811)
    original = Reader(16, twelve=True).eval()
    f = fixture()
    teacher = EvidenceReader(16, 12).inherit(original).eval().requires_grad_(False)
    # Compare inference kernels with identical gradient flags on both models.
    net = EvidenceReader(16, 4, fade=True).inherit(teacher).eval().requires_grad_(False)
    with torch.no_grad():
        # The old depth interpolator uses lerp(.,.,1). In floating point the
        # teacher must still reproduce its endpoints.
        y, h = teacher.targets(f)
        torch.testing.assert_close(original(f, 1), y)
        assert h.shape == (2, 8, 96)
        assert torch.equal(y, teacher(f))
        assert torch.equal(y, net(f, 1))
        deployed = EvidenceReader(16, 4).eval().requires_grad_(False)
        deployed.load_state_dict(
            {k: p for k, p in net.state_dict().items() if not k.startswith("extra.")}
        )
        assert torch.equal(deployed(f), net(f, 0))
    with pytest.raises(ValueError):
        deployed(f, 0.01)
    assert len(deployed.layers) == 4 and len(teacher.layers) == 12 and not deployed.extra


def test_real_optimizer():
    torch.manual_seed(1)
    f = fixture()
    m = EvidenceReader(16, 12).eval().requires_grad_(False)
    learner = EvidenceReader(16, 4, fade=True).inherit(m)
    run = Run.create("forecast", learner, m)
    changed = learner.layers[0].up.weight.detach().clone()
    got = run.update((f, torch.tensor([[0], [96]]), 1), torch.ones(2), 1.0, 1, 7)
    assert torch.isfinite(got).all() and got[-1] > 0
    assert not torch.equal(learner.layers[0].up.weight, changed)
    assert all(p.grad is None for p in m.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in learner.parameters())
