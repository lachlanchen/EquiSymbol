from collections import Counter
import numpy as np
import torch
import pytest
from equisymbol.window_reader import Reading, windows, INTERVAL
from research.article_views import source, law


def case():
    logits = torch.tensor(
        [
            [0.0, 2.0, 1.0],
            [0.0, -torch.inf, 2.0],
            [0.0, -1.0, 1.0],
            [3.0, 2.0, 2.0],
            [1.0, 1.0, 2.0],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    strength = torch.tensor(
        [3.0, 0.0, -1.0, 0.0, 1.0], dtype=torch.float64, requires_grad=True
    )
    langs = torch.zeros((5, 2), dtype=torch.float64, requires_grad=True)
    r = Reading(logits, strength, langs)
    prior = torch.tensor([0.6, 0.4, 0.1, 0.2, 0.7], dtype=torch.float64).log()
    members = torch.tensor([[0, 1, -1], [2, 3, 4]])
    target = torch.tensor([[-1], [2], [2], [-1], [-1]])
    return r, prior, members, target, torch.tensor([0, 1])


def test_flat_distribution_on_every_legal_address():
    r, p, m, t, y = case()
    local, v, _ = law.losses(r, p, m, t, y)
    for row, (ids, owner, index) in enumerate([([0, 1], 1, 2), ([2, 3, 4], 2, 2)]):
        scaled = (p[ids] + r.strength[ids]).exp()
        full = scaled[:, None] * torch.softmax(r.logits[ids], -1)
        a = full / full.sum()
        assert a[ids.index(owner), index].item() == pytest.approx(
            float(torch.exp(-local[row] - v[row]).detach()), abs=1e-12
        )
        assert (a[ids.index(owner)] / a[ids.index(owner)].sum())[
            index
        ].item() == pytest.approx(float(torch.exp(-local[row]).detach()), abs=1e-12)
        diffs = torch.autograd.grad(
            -a[ids.index(owner), index].log() - local[row] - v[row],
            (r.strength, r.logits),
            retain_graph=True,
        )
        assert all(d.abs().max().item() < 1e-14 for d in diffs)


def test_owner_is_an_independent_lesson():
    r, p, m, t, y = case()
    local, v, _ = law.losses(r, p, m, t, y)
    assert torch.autograd.grad(local.sum(), r.strength, allow_unused=True)[0] is None
    # Change just the first pair of support logits. Only its page penalty reacts.
    r2 = r._replace(strength=r.strength + torch.tensor([-1000, 1000, 0, 0, 0]))
    u, w, _ = law.losses(r2, p, m, t, y)
    assert torch.equal(u, local) and w[1] == v[1] and w[0] < v[0]
    adds = torch.tensor([2.0, 2.0, -10.0, -10.0, -10.0])
    _, shift, _ = law.losses(r._replace(strength=r.strength + adds), p, m, t, y)
    assert torch.allclose(v, shift)
    (grad,) = torch.autograd.grad(v.sum(), (r.strength,))
    np.testing.assert_array_equal(
        grad.detach().numpy() < 0, [False, True, True, False, False]
    )


def records(numbers, n=250):
    return [
        dict(
            address=[a, p, k],
            passage=str(p) * n,
            question="Find?",
            sites=[(0, 1)],
            absent=False,
            id=str((a, p, k)),
        )
        for a, p in numbers
        for k in (0, 1)
    ]


def test_publishers_boundaries_and_gaps():
    count = Counter()
    data = records(
        [(0, i) for i in (0, 1, 2, 4, 5, 6, 7, 8, 9)] + [(1, i) for i in (0, 1, 2, 3)]
    )
    result = list(source.pages(data, count))
    assert [(a, p, len(text)) for a, p, text, entries in result] == [
        (0, 4, 1003),
        (1, 0, 1003),
    ]
    assert count["incomplete"] == 5 and count["questions"] == 26


def test_one_owner_per_start_even_at_full_width():
    for n, q in ((1000, 256), (3350, 1), (3350, 256)):
        plan = windows(n, q)
        assert len(plan) >= 2
        starts = [(x, w) for w in plan for x in range(w.first, w.stop)]
        assert [x for x, w in starts] == list(range(n))
        for x, w in starts:
            assert w.address(x, min(x + INTERVAL, n)) // INTERVAL == x - w.origin


def test_coordinates_and_repeated_answers(monkeypatch):
    data = records([(0, i) for i in range(4)])
    data[0].update(sites=[], absent=True)
    data[3].update(sites=[(1, 2), (2, 3)])
    monkeypatch.setattr(source, "papers", lambda training: data)
    train, c = source.assemble(True)
    dev, v = source.assemble(False)
    assert c["retained"] == 6 and v["retained"] == 4
    assert [x["sites"] for x in dev] == [[(i * 251, i * 251 + 1)] for i in range(4)]
    assert set(r["key"] for r in dev) <= set(r["key"] for r in train)
