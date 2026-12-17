import pytest
import torch
import numpy as np
from equisymbol.phrase_execution import Execution
from equisymbol.phrase_runs import Lexicon
from equisymbol.phrase_reader import Reader
from equisymbol.visual_support import Support, SupportedExecution, participation, observe, SCALARS, WIDTH
from research.visual_phrases.test_reader import fixture


@pytest.mark.parametrize("t,w", [(1, 1), (7, 3), (6, 19), (12, 96)])
def test_dense(t, w):
    torch.manual_seed(8187)
    scores = torch.randn(3, t, w, dtype=torch.float64, requires_grad=True)
    live = torch.arange(t)[:, None] + torch.arange(w) < t
    p = scores.masked_fill(~live, -torch.inf).flatten(1).softmax(-1).view_as(scores)
    marks = torch.randn(3, t, 4, dtype=torch.float64)
    dense = sum(
        p[:, i, j : j + 1] * marks[:, i : i + j + 1].mean(1)
        for i in range(t)
        for j in range(min(t - i, w))
    )
    weights = participation(p)
    sparse = (weights[..., None] * marks).sum(1)
    torch.testing.assert_close(weights.sum(1), torch.ones(3, dtype=torch.float64), atol=2e-14, rtol=0)
    torch.testing.assert_close(dense, sparse, rtol=0, atol=2e-14)

    def grad(v):
        return torch.autograd.grad(v.square().sum(), scores, retain_graph=True)[0]

    torch.testing.assert_close(grad(dense), grad(sparse), atol=2e-14, rtol=0)


def test_one_vote_per_interval():
    p = torch.zeros(1, 7, 5)
    p[0, 1, 4] = 0.5
    p[0, 6, 0] = 0.5
    torch.testing.assert_close(participation(p), torch.tensor([[0.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.5]]))


def test_unchanged():
    x = fixture()
    model = Reader(12).eval().requires_grad_(False)
    out = observe(model, x)
    base = model(x)
    assert torch.equal(out.site, base.argmax(-1)) and out.features.isfinite().all()
    torch.testing.assert_close(
        out.concentration, (base.max(-1).values - base.logsumexp(-1)).exp(), rtol=0, atol=0
    )
    head = Support()
    head.normalize(out.features)
    torch.nn.functional.cross_entropy(head(out.features), torch.tensor([0, 2])).backward()
    assert all(p.grad is None for p in model.parameters())
    assert all(torch.isfinite(p.grad).all() for p in head.parameters())
    assert 20519132 + sum(p.numel() for p in head.parameters()) + 2 * SCALARS <= 21275320


def test_scalar_no_access():
    m = Support(scalar=True).eval()
    first = torch.randn(9, WIDTH)
    second = first.clone()
    second[:, :-SCALARS].normal_()
    assert torch.equal(m(first), m(second))


def test_original_api():
    d = Lexicon([(), (), (), (), (1,), (2,), (1, 2, 3)], [0, 0, 0, -50, -2, -4, -3])
    net = Reader(7).eval().requires_grad_(False)
    path = Execution(net, d)
    addition = SupportedExecution(path, {"sample": Support().eval()})
    for n in [2, 32, 960]:
        data = np.arange(n) % 5, torch.randn(n, 384), np.zeros((n, 18), np.float32), 1
        assert addition(*data) == path(*data)
        assert np.isfinite(addition.values()["sample"])
        with pytest.raises(ValueError):
            addition.values()
