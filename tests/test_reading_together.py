"""Enumerate actual global actions including the merged null and empty support."""

from types import SimpleNamespace as V
import pytest
import torch
from equisymbol import reading_together as law


def sample():
    rng = torch.Generator().manual_seed(212)

    def z(*shape):
        return torch.randn(
            shape, dtype=torch.float64, generator=rng, requires_grad=True
        )

    def stub():
        mask = torch.tensor(
            [[1, 0, 0, 1], [1, 1, 1, 0], [0, 1, 1, 1]], dtype=torch.bool
        )
        valid = z(3, 4).masked_fill(~mask, -torch.inf)
        return V(
            first=z(3),
            word=z(3, 8),
            span=valid.reshape(3, 2, 2),
            logits=valid,
            strength=z(3),
        )

    return (
        stub(),
        stub(),
        torch.tensor([0.25, 0.75, 1.0], dtype=torch.float64).log(),
        torch.tensor([[0, 1], [2, -1]]),
    )


def explicit(net, prior, members, kind, locations):
    articles = kind == "joint"
    out = []
    for ids in members:
        scores = []
        fixed = prior.new_zeros(8)
        if kind != "words":
            fixed[2] = 1
        for i in ids:
            if i < 0:
                continue
            weight = prior[i].exp()
            row = (net.logits if articles else net.span)[i].flatten()
            total = (net.strength if articles else net.first)[i].exp()
            use = torch.isfinite(row)
            scores.append(total * weight * row[use].softmax(0))
            if not articles:
                fixed = fixed + weight * net.word[i].exp()
        address = torch.cat(scores)
        raw = torch.cat([address if locations else address.sum().view(1), fixed])
        out.append(raw / raw.sum())
    return out


@pytest.mark.parametrize("teacher", ["joint", "words"])
@pytest.mark.parametrize("location", [True, False])
def test_response_law_and_derivative(teacher, location):
    x, t, p, m = sample()
    student = law.distribution(x, p, m, "student")
    target = law.distribution(t, p, m, teacher)
    h, c = law.information(student, target, m, locations=location)
    left = explicit(x, p, m, "student", location)
    right = explicit(t, p, m, teacher, location)
    truth = torch.stack(
        [-(a.log() * b.detach()).sum() for a, b in zip(left, right, strict=True)]
    )
    assert torch.allclose(h + c, truth, atol=1e-12, rtol=0)
    assert (c >= 0).all()
    raw = (x.first, x.word, x.span)
    expected = torch.autograd.grad(
        truth.sum(), raw, allow_unused=True, retain_graph=True
    )
    found = torch.autograd.grad((h + c).sum(), raw, allow_unused=True)
    for a, b in zip(expected, found, strict=True):
        if b is None:
            assert a is None or a.abs().max() < 1e-12
        else:
            assert torch.isfinite(b).all() and torch.allclose(a, b, atol=1e-12, rtol=0)
    assert t.first.grad is None


def test_variation_is_hidden_until_addresses_are_compared():
    x, _, p, m = sample()
    reverse = V(**vars(x))
    reverse.span = x.span.flatten(1).clone()
    reverse.span[0] = reverse.span[0].flip(0)
    a = law.distribution(x, p, m, "student")
    b = law.distribution(reverse, p, m, "student")
    base, orig = law.information(a, a, m, locations=True)
    cost, confused = law.information(a, b, m, locations=True)
    assert torch.equal(base, cost)
    assert confused[0] > orig[0] and confused[1] == orig[1]


def test_weights_and_invalid_input():
    x, t, p, m = sample()
    labels = torch.tensor([[0, 0, 1, 2], [0, 0, 1, 0]])
    z = law.teaching(x, t, (p, m, None, None), labels, article=True, locations=True)
    assert z.shape == (2, 2) and (z[0] > 0).all() and (z[1] == 0).all()
    with pytest.raises(ValueError):
        law.distribution(x, p, m, "other")
    with pytest.raises(ValueError):
        law.distribution(t, p[:1], m, "words")
