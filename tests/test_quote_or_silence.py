import numpy as np
import pytest
import torch
from equisymbol import quote_or_silence as s
from equisymbol.evidence_reader import EvidenceReader
from equisymbol.phrase_reader import Field


def field():
    return Field(
        torch.tensor(
            [[0, 5, 6, 7, 2, 8, 9, 10, 2, 1], [0, 6, 2, 8, 9, 10, 2, 1, 1, 1]]
        ),
        torch.tensor([[1, 2, 3, 5, 5, 6, 6, 6, 7, 7], [1, 1, 3, 3, 4, 5, 5, 0, 0, 0]]),
        torch.randn(2, 10, 384),
        torch.rand(2, 10, 18),
        torch.tensor([[3, 7], [2, 5]]),
    )


def test_shared_prefix_exact_and_gradients():
    torch.manual_seed(122)
    batch = field()
    net = EvidenceReader(48, depth=12).eval().requires_grad_(False)
    net.book.codes.random_(0, 250)
    view = s.locate(net, batch)
    expected = net(batch)
    winner = expected.argmax(dim=1)
    assert torch.equal(winner, view.site)
    torch.testing.assert_close(
        (expected.gather(1, winner[:, None]) - expected.logsumexp(-1, keepdim=True)),
        view.log_mass,
        rtol=0,
        atol=0,
    )
    assert not view.early.requires_grad
    head = s.Decision().initialize(net)
    assert all(
        a.data_ptr() != b.data_ptr() and torch.equal(a, b)
        for a, b in zip(
            head.tail.parameters(), net.layers[4:].parameters(), strict=True
        )
    )
    logits = head(view)
    assert logits.shape == (2, 3)
    logits[:, 0].sum().backward()
    assert all(
        x.grad is not None and torch.isfinite(x.grad).all() for x in head.parameters()
    )
    assert head.mark.grad.abs().sum() > 0 and all(
        x.grad is None for x in net.parameters()
    )
    with pytest.raises(ValueError):
        s.locate(net.train(), batch)


def test_exact_physical_fraction():
    batch = field()
    answer, ask = s.regions(batch, batch.marks, torch.tensor([4 * 96 + 4, 2 * 96 + 4]))
    assert answer[0].tolist() == [0, 0, 0, 0, 0, 1, 3, 1, 0, 0]
    assert answer[1].tolist() == [0, 0, 0, 2, 1, 2, 0, 0, 0, 0]
    assert ask.argmax(1).tolist() == [1, 1]
    assert ask.sum(1).tolist() == [3, 2]
    test = torch.arange(20).reshape(2, 10, 1).float()
    assert s.mean_by_mark(test, answer).tolist() == [[6.0], [14.0]]


def test_three_events_and_unavailable():
    z = torch.tensor([[0.1, 0.6, 0.3], [0.4, 0.2, 0.4]])
    support, presence = s.odds(z.log())
    assert support[0] < 0 < presence[0] and support[1] == 0
    assert s.publish(0.0, 0.0)
    assert s.Verdict("q", False, 0.0, 1.0).answer is None
    assert s.Verdict("q", True, 1.0, 1.0).answer == "q"
    with pytest.raises(ArithmeticError):
        s.publish(float("nan"), 0.1)


def test_ranks_randomized_exhaustion():
    rng = np.random.default_rng(808)
    for n in (7, 12, 13, 24, 35, 98):
        for x in (rng.normal(size=n), rng.integers(0, 3, size=n)):
            rejected = []
            for j in range(n):
                y = np.delete(x, j)
                m = np.r_[y, y + 5, [-8, -9]]
                z = s.threshold(
                    m,
                    [0] * (2 * n - 2) + [1, 2],
                    [0] * (n - 1) + [1] * (n - 1) + [0, 1],
                )
                k = 8 * n // 100
                assert z["threshold"] == (None if k == 0 else sorted(y)[k - 1])
                rejected.append(not s.publish(float(x[j]), z["threshold"]))
            assert sum(rejected) <= 8 * n // 100
    with pytest.raises(ValueError):
        s.threshold([1.0, np.inf], [0, 0], [0, 1])


def test_frontier():
    h = np.array([0.6, 0.2, 0.08, 0.02, 0.1])
    a = np.array([0.1, 0.4, 0.04, 0.46, 0])
    policies = np.indices([3] * 5).reshape(5, -1).T / 2
    for price in (0.01, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0):
        gate = h >= price * a
        same = policies[policies @ h >= gate @ h - 1e-10]
        assert np.all(same @ a >= gate @ a - 1e-10)
