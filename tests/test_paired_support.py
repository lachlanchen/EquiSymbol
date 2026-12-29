"""Check literal hidden taps, strict decisions, and conditional signs."""

from collections import Counter
import numpy as np
import torch
import pytest
from equisymbol import paired_support as ps
from equisymbol import quote_or_silence as ref
from equisymbol.phrase_reader import Reader, Field, SPECIAL


def training_case():
    torch.manual_seed(123)
    n = 71
    reader = Reader(n, twelve=True)
    if len(reader.extra):
        reader.layers.extend(reader.extra)
        reader.extra = torch.nn.ModuleList()
    reader.eval().requires_grad_(False)
    reader.book.codes.random_(0, 128)
    assert SPECIAL < n and len(reader.layers) == 12
    words = torch.randint(SPECIAL, n, (3, 23))
    marks = torch.arange(23).expand(3, -1).clone()
    sizes = torch.tensor([[4, 19], [7, 12], [3, 6]])
    f = Field(words, marks, torch.randn(3, 23, 384), torch.rand(3, 23, 18), sizes)
    return reader, f


def test_multiple_views_same_selection():
    reader, f = training_case()
    old = ref.locate(reader, f)
    idx, x = ps.observe(reader, f)
    assert torch.equal(old.site, idx)
    assert torch.equal(x[:, -1:], old.log_mass)
    assert x.shape == (3, ps.VECTOR)
    assert torch.allclose(x[:, :384], old.early[:, 0])
    assert torch.allclose(
        x[:, 384:768], ref.mean_by_mark(old.early, old.query), atol=1.0e-6
    )
    assert torch.allclose(
        x[:, 768:1152], ref.mean_by_mark(old.early, old.focus), atol=1.0e-6
    )
    subject = ps.Probe().eval()
    assert subject(x).shape == (3, 5)
    assert sum(t.numel() for t in subject.parameters()) < 1000000


def test_pool_tracks_group_copies_blank_remainder():
    field = torch.randn(3, 12, 384)
    w = torch.zeros(3, 3, 12)
    w[:, 0, 1] = 2.0
    w[:, 1, :3] = torch.tensor([1, 3, 1])
    raw = ps.pools([field], w).view(3, 4, -1)
    assert torch.allclose(raw[:, 1], field[:, 1])
    assert torch.allclose(
        raw[:, 2], (field[:, 0] + 3 * field[:, 1] + field[:, 2]) / 5, atol=2e-6
    )
    assert raw[:, 3].eq(0).all()


def test_paired_loss_signs_and_single_control():
    torch.manual_seed(123)
    x = torch.randn(256, 5, requires_grad=True)
    truth = torch.randint(0, 3, (128,))
    lang = torch.randint(0, 2, (128,))
    control = ps.objective(x, truth, lang, 0.0)[0]
    coupled = ps.objective(x, truth, lang, 0.5)[0]
    assert coupled > control
    coupled.backward()
    assert x.grad[128:192, 0].lt(0).all() and x.grad[128:192, 2].gt(0).all()
    assert x.grad[192:, 0].gt(0).all() and x.grad[192:, 2].lt(0).all()
    assert torch.equal(x.grad[128:192], -x.grad[192:])
    delta = torch.randn(64)
    y = x.detach().clone()
    y[128:, 0] += delta.repeat(2)
    assert ps.objective(y, truth, lang, 0.5)[0].item() == pytest.approx(
        float(coupled.detach())
    )


def test_optimal_policy_with_ties():
    rng = np.random.default_rng(365)
    for k in range(99):
        n = 15 + 5 * k
        y = rng.integers(0, 3, n)
        y[:3] = [0, 1, 2]
        v = rng.integers(-10, 10, len(y)).astype("d")
        actual = ps.threshold(v, y)
        p = Counter(y)

        def option(cut):
            hits = Counter(y[v >= cut])[0]
            blocked = Counter(y[v < cut])[2]
            return (hits * p[2] + blocked * (p[0] + p[1]), hits, cut)

        best = max(choice for choice in map(option, set(v)) if choice[1] >= 0.65 * p[0])
        assert best[1:] == (actual["hits"], actual["threshold"])
    with pytest.raises(ValueError):
        ps.threshold([0.1], [0])
    with pytest.raises(ValueError):
        ps.threshold([0.1, float("nan")], [0, 2])


def test_no_script_argument():
    cuts = [dict(threshold=0), dict(threshold=1.0)]
    assert ps.release([1.0, 2.0, 1.0, 3.0, 2.0], cuts)["accepted"]
    assert not ps.release([1.0, 2.0, 1.0, 2.0, 3.0], cuts)["accepted"]
    assert ps.release([2.0, 2.0, 1.0, 2.0, 3.0], cuts)["accepted"]
    with pytest.raises(ValueError):
        ps.release([1.0, 2.0, 1.0, float("inf"), 3.0], cuts)
