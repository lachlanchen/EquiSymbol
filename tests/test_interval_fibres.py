import pytest
import torch
from equisymbol import interval_fibres as ic
from equisymbol import run_prior as rp


def small():
    # Three cuts within a single coarse run, two cuts spanning into the
    # next one and one cut within the latter. The first mark belongs to the question.
    words = torch.tensor([[0, 8, 2, 2, 5, 7, 2, 1], [0, 19, 2, 2, 9, 2, 1, 1]])
    marks = torch.tensor([[1, 4 + 4096, 4 + 3072, 5 + 3072, 0], [1, 4 + 3072, 0, 0, 0]])
    return ic.Field(
        words,
        marks,
        torch.randn(2, 5, 384),
        torch.zeros(2, 5, 18),
        torch.tensor([[1, 3], [1, 1]]),
    )


def inputs(f):
    g = ic.bands(f)
    return (
        g,
        torch.randn(2, 8 * ic.W, dtype=torch.float64),
        torch.randn(2, 5 * ic.W, dtype=torch.float64),
    )


def test_law():
    torch.manual_seed(123)
    g, a, b = inputs(small())
    a.requires_grad_()
    b.requires_grad_()
    both, flat = ic.lift(a, b, g)
    for i in range(2):
        choices = {}
        for j in range((3, 1)[i]):
            for k in range(j, (3, 1)[i]):
                u, v = 4 + (j == 2), 4 + (k == 2)
                choices.setdefault(ic.W * u + (v - u), []).append(
                    ic.W * (1 + j) + k - j
                )
        prob = both[i].softmax(0)
        weights = a[i, list(choices)].softmax(0)
        assert torch.equal(g.allow[i], both[i].isfinite())
        for (row, ids), w in zip(choices.items(), weights, strict=True):
            torch.testing.assert_close(prob[ids], w * b[i, ids].softmax(0))
            torch.testing.assert_close(flat[i, ids], a[i, row] + b[i, ids])
    j = torch.randn_like(a) * 8000
    changed, old = ic.lift(a, b + j.gather(1, g.rows), g)
    torch.testing.assert_close(both, changed)
    assert not torch.allclose(old, flat)
    loss = -both.log_softmax(1)[0, ic.W + 1]
    da, db = torch.autograd.grad(loss, (a, b))
    assert torch.isfinite(da).all() and torch.isfinite(db).all()
    assert db[0, ic.W + 1] < 0 and db[0, ic.W + 2].abs() < 1e-15
    assert db[0, ic.W].item() > 0
    torch.testing.assert_close(db.sum(), db.new_zeros(()))


def test_multiplicity():
    g, a, b = inputs(small())
    corrected, old = ic.lift(a * 0, b * 0, g)
    assert old[0].softmax(0)[ic.W].item() == pytest.approx(1 / 6)
    assert corrected[0].softmax(0)[ic.W].item() == pytest.approx(1 / 9)
    assert corrected[0].argmax() == 3 * ic.W
    raw = torch.zeros(2, 8, 2)
    raw[:, 4] = 1
    assert ic.frozen(raw, g).argmax(1).tolist() == [2 * ic.W, ic.W]
    with pytest.raises(ValueError):
        ic.lift(a[:, :-1], b, g)


def test_full_reader():
    f = small()
    g = ic.bands(f)
    input = rp.Reading(
        tuple(torch.randn(2, 8, rp.D) for _ in range(3)), torch.randn(2, 8, 2)
    )
    module = ic.CutReader()
    score, _ = module(f, g, input)
    value = -score.log_softmax(1)[0, ic.W + 2]
    value.backward()
    assert all(
        w.grad is not None and torch.isfinite(w.grad).all() for w in module.parameters()
    )


def test_positions():
    i, f = rp.positions(torch.tensor([3, 512, 888]), 888)
    assert torch.equal(i[1, :512], torch.arange(2, 514))
    assert i[2, -1] == 513 and f[1].eq(0).all()
    assert (i[2, :-1] <= i[2, 1:]).all()
    assert (f[2] > 0).any()
