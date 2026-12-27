from fractions import Fraction as Q
import torch
import pytest

from equisymbol.reading_on import filter as f, model as m


def enumerate_paths(source, words, prob, jump, gate, hidden=False):
    """Enumerate all hidden routes, including every origin of a repeated mark."""
    options = [(Q(1), (), -1)]
    for step, y in enumerate(words):
        after = []
        for mass, path, prev in options:
            rate = (
                gate[step]
                if (0 <= prev < len(source) - 1 and source[prev + 1] != 0)
                else Q(0)
            )
            if hidden and prev == 1:
                rate /= 2

            def use(probability, origin, address):
                if probability > 0:
                    after.append(
                        (mass * probability, path + ((origin, address),), address)
                    )

            use((1 - rate) * prob[step][y], "draw", -1)
            for i, v in enumerate(source):
                if v == y and v > 0:
                    use((1 - rate) * jump[step][i], "jump", i)
                    if i == prev + 1:
                        use(rate, "continue", i)
        options = after
    return sum(p[0] for p in options), len(options)


def test_routes_and_ambiguity():
    x = [0, 1, 2, 0, 1, 2, 2, 0]
    y = [1, 2, 2, 0]
    p = [[Q(1, 10), Q(2, 10), Q(2, 10)]] * 4
    j = [[Q(int(z != 0), 10) for z in x]] * 4
    r = [Q(3, 4)] * 4
    expected, n = enumerate_paths(x, y, p, j, r)
    assert n > 32 and expected != enumerate_paths(x, y, p, j, r, True)[0]

    def dbl(w):
        return torch.tensor([w], dtype=torch.float64)

    xx = torch.tensor([x])
    yy = torch.tensor([y])
    p0 = dbl(p)
    j0 = dbl(j)
    g = dbl(r)
    truth = p0.gather(2, yy[:, :, None]).squeeze(2)
    pred = f.observed(xx, yy, j0, truth, g)
    assert abs(pred.sum().exp().item() - float(expected)) < 1e-14
    assert torch.autograd.gradcheck(
        lambda a, b, c: f.observed(xx, yy, a, b, c),
        tuple(v.requires_grad_(True) for v in (j0, truth, g)),
    )


def test_boundary_is_reset_and_tie_goes_to_drawing():
    x = torch.tensor([[0, 3, 1, 0, 2, 0]])
    prev = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
    start = torch.tensor([[0.0, 0.25, 0.25]])
    point = torch.tensor([[0.0, 0.25, 0.25, 0.0, 0.0, 0.0]])
    a = f.write(prev, x, start, point, torch.tensor([0.75]), 4)
    assert (
        a[0].item() == 1
        and a[2].item() == 0
        and a[3].item() == -1
        and a[4].item() == 0.5
    )
    assert a[1][0, 2] == 0.5 and a[-1].sum() == 1
    assert a[-1][0, 2] == 0.25
    # A source-only mark can win, with its actual address.
    b = f.write(
        prev,
        x,
        start * 0.25,
        point * 0 + torch.tensor([[0, 0.875, 0, 0, 0, 0]]),
        torch.ones(1),
        4,
    )
    assert b[0].item() == 3 and b[3].item() == 1


def test_sentence_filter_and_unknown():
    q = torch.tensor([[0, 1, 8, 0, 8, 3, 8, 0], [0, 1, 2, 3, 0, 2, 3, 0]])
    pri = torch.zeros_like(q).float()
    for _ in range(11):
        g, p, v = f.proposal(
            torch.randn(2, 6),
            torch.randn(2, 8).masked_fill(q == 0, -torch.inf),
            torch.randn(2, 2),
            True,
        )
        w, pri, _, _, mass, _, _, law = f.write(pri, q, g, p, v, 9)
        assert torch.allclose(law.sum(-1), torch.ones(2))
        assert torch.all(law[:, 0] >= f.RETURN * f.SMOOTH / 6)
        assert torch.all(pri.sum(-1) < 1 + 1e-5)
        assert torch.all(law.max(1).values == mass)
        assert torch.all((pri > 0) <= (q == w[:, None]))


def test_orthogonal_product_values():
    torch.manual_seed(8)
    n = 9103
    module = m.Fold(n)
    x = torch.randn(1, 5, m.D)
    locs = module.sides(x).view(5, 2, module.side, m.RANK)
    logits = module(x)[0]
    reference = torch.stack(
        [
            torch.outer(a[:, 0], b[:, 0])
            + torch.outer(a[:, 1], b[:, 1])
            + torch.outer(a[:, 2], b[:, 2])
            + torch.outer(a[:, 3], b[:, 3])
            for a, b in locs
        ]
    )
    assert torch.allclose(logits * 2, reference.flatten(1)[:, :n], atol=1e-5)
    assert (m.D + 1) * n >= 10 * sum(p.numel() for p in module.parameters())


@pytest.mark.parametrize("arm", ["fold", "follow", "jump"])
def test_same_visible_history(arm):
    torch.manual_seed(783)
    x = torch.tensor([[0, 1, 1, 2, 0, 1, 3, 4, 5, 0], [0, 2, 3, 0, 1, 4, 0, 0, 0, 0]])
    y = torch.tensor([[1, 3, 4, 0], [2, 1, 3, 0]])
    body = [torch.randn(2, 10, 768) for _ in range(3)]
    basis = torch.randn(19, 768)
    encoded = (*body, torch.randn(2, 10, 2), torch.ones(2, 1, 1, 10, dtype=torch.bool))
    model = m.Writer(19, arm).eval()
    scores = model(basis, x, y, encoded)
    assert torch.isfinite(scores).all()
    (-scores.mean()).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    first = model.generate(basis, x, encoded, limit=7)
    second = model.generate(basis, x, encoded, limit=7, cache=False)
    assert torch.allclose(first, second, atol=1e-5)
    yp = first[:, :, 0].long()
    assert torch.allclose(first[:, :, 3].log(), model(basis, x, yp, encoded), atol=1e-5)


def test_physical_panel_filter():
    from research.reading_on import prepare as pr

    scratch = pr.Book()

    def shape(t):
        return b"".join(bytes((s,)) * 128 for s in t)

    p = shape(range(90))
    q = shape([57, 58])
    scratch.keep("x", p, q)
    assert scratch.rejects(shape(range(91, 99)), q)
    assert scratch.rejects(shape(range(22, 64)), shape([128]))
    assert not scratch.rejects(shape(range(22, 63)), shape([128]))
    assert not scratch.rejects(shape(range(1, 33)), shape([54, 58]))
