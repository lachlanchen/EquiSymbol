"""Check the actual free search against enumeration on a tiny open alphabet."""

from itertools import product
import numpy as np
import torch
import pytest
from equisymbol.visual_dialogue import phrase_writer as p


def bank():
    letters = np.arange(5 * 4 * 4, dtype=np.uint8).reshape(5, 4, 4)
    letters[0] = 0
    words = np.array(
        [[2, 2, 2, 2], [2, 2, 2, 2], [4, 1, 1, 1], [1, 1, 1, 1], [1, 3, 2, 2]]
    )
    return p.Book(letters, words, 4, "cpu")


def outputs(gate):
    def draw(*shape):
        return torch.randn(*shape, dtype=torch.float64)

    n = len(gate)
    return p.Scores(
        draw(n, 4, 4), draw(n, 5), draw(n, 5), torch.tensor(gate, dtype=torch.float64)
    )


def exhaust(y, b, k):
    letters = y.letters[k].softmax(-1).numpy()
    rho = y.gate[k].sigmoid().item()
    values = {
        q: (1 - rho) * np.prod(letters[range(4), list(q)])
        for q in product(range(4), repeat=4)
    }
    for row, v in zip(b.library.tolist(), y.binding[k].softmax(-1).tolist()):
        key = tuple(row)
        values[key] = values.get(key, 0.0) + rho * v
    return values


def test_free_matches_complete_search():
    torch.manual_seed(84)
    b = bank()
    y = outputs([-20, -5, -4, -3, -2, -1, 0, 1, 3, 4, 14])
    d = p.posterior(y, b)
    result = p.top(d, b)
    gaps = p.margins(d, b)
    assert torch.allclose(d.binding.exp().sum(1), torch.ones(11, dtype=torch.float64))
    for k, row in enumerate(result["mixture"].tolist()):
        scores = exhaust(y, b, k)
        assert sum(scores.values()) == pytest.approx(1.0, abs=1e-14)
        assert tuple(row) == max(scores, key=scores.get)
        first, second = sorted(scores.values(), reverse=True)[:2]
        assert gaps["mixture"][k].item() == pytest.approx(
            np.log(first / second), abs=2e-12
        )
    assert any(tuple(x) not in b.index for x in result["mixture"].tolist())


def test_fully_unread_positions_are_not_the_drawing():
    b = bank()
    y = outputs([0.0, 0.0])
    d = p.posterior(y, b)
    v = b.index[(4, 1, 1, 1)]
    assert torch.isneginf(d.product[:, v]).all()
    assert torch.isfinite(d.combined[:, v]).all()
    assert torch.allclose(d.combined[:, v].exp(), d.binding[:, v].exp() / 2)
    asks = torch.tensor([[[4, 1, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1], [2, 1, 2, 1]]] * 2)
    ids = torch.tensor([[v, -1, 2, -1]] * 2)
    scores = p.options(d, asks, ids, 4)
    assert torch.equal(scores["mixture"][:, 0], d.combined[:, v])
    assert torch.isneginf(scores["mixture"][:, 1]).all()
    assert torch.isneginf(scores["binding"][:, 3]).all()
    assert torch.isfinite(scores["mixture"][:, 3]).all()


def test_pool_can_reverse_a_word():
    b = bank()
    y = outputs([8.0])
    y.binding[0] = torch.tensor([0.2, 0.2, 0.12, 0.3, 0.18]).double().log()
    z = p.posterior(y, b)
    assert p.top(z, b)["binding"].tolist() == [[2, 2, 2, 2]]
    y.binding[0] = torch.tensor([-8.0, -8.0, 0.0, 0.0, -5.0])
    assert p.top(p.posterior(y, b), b)["binding"].tolist() == [[4, 1, 1, 1]]


def test_free_ties_and_a_different_winner():
    b = bank()
    y = outputs([-50.0])
    y.letters.zero_()
    d = p.posterior(y, b)
    assert p.top(d, b)["letters"].tolist() == [[0, 0, 0, 0]]
    assert p.margins(d, b)["letters"].item() == 0
    # All three terms at one gap can compete. Winner is neither head's winner.
    alphabet = np.zeros((4, 4, 4), dtype=np.uint8)
    k = p.Book(alphabet, [[1, 1, 1, 1], [2, 1, 1, 1], [3, 1, 1, 1]], 4, "cpu")
    probs = torch.zeros(1, 4, 4)
    probs[0, 0] = torch.tensor([0.0, 0.55, 0.05, 0.4])
    probs[0, 1:, 1] = 1.0
    y = p.Scores(
        probs.log(), None, torch.tensor([[0.05, 0.55, 0.40]]).log(), torch.zeros(1)
    )
    answers = p.top(p.posterior(y, k), k)
    assert [answers[i][0, 0].item() for i in ("letters", "binding", "mixture")] == [
        1,
        2,
        3,
    ]


def test_no_target_access_and_cache():
    b = bank()
    net = p.Writer(
        b.terms, p.Shape(width=24, heads=3, hidden=48, blocks=1, classes=4, side=4)
    )
    field = torch.ones(4, 64, dtype=torch.long)
    field[:, :12] = 4
    field[:, 30:34] = 0
    z = net(field, b)
    hidden = field.clone()
    hidden[:, 30:34] = torch.randint(1, 5, (4, 4))
    other = net(hidden, b, net.eye(b))
    assert all(torch.equal(a, x) for a, x in zip(z, other))
    expected = p.prior(net.reader, field, net.eye(b).cells, 4)
    assert torch.equal(expected, z.letters)
    values = p.observe(z, b, torch.tensor([0, 1, 2, 3]))
    assert torch.isfinite(values).all() and values.shape == (4, 4)
    values.sum().backward()
    assert all(v.grad is not None and v.grad.isfinite().all() for v in net.parameters())
    assert net.inventory()["table"] == 25 * 5
    small = p.Writer(5, net.reader.shape, with_table=False)
    small.load_state_dict(
        {k: v for k, v in net.state_dict().items() if not k.startswith("table.")}
    )
    assert torch.equal(small(field, b).binding, z.binding)
