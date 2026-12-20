import math
import torch
import pytest
from research.parallel_reading import loss as L


def test_log_harmonic_mass_gradient_and_sharp_bound():
    z = torch.tensor(
        [[0.1, 0.4, 2, 3], [0, 0, 0, math.log(2)]],
        dtype=torch.float64,
        requires_grad=True,
    )
    y = L.difficulty(z)
    assert torch.allclose(y.exp(), z.detach().exp().mean(-1))
    assert y[1].item() == pytest.approx(L.MAJORITY)
    y.sum().backward()
    assert torch.allclose(z.grad, z.detach().softmax(-1))
    assert L.difficulty(torch.tensor([[9000.0, 1.0, 1.0, 1.0]])).isfinite()
    assert torch.autograd.gradcheck(L.difficulty, (z,))


def test_permutation_and_actual_fork():
    answers = [[4, 0], [4, 0], [4, 12, 0], [4, 12, 0]] * 3
    idx = L.positions(answers)
    assert idx[:4] == [1, 3, 5, 8]
    nll = torch.arange(30, dtype=torch.double) / 10
    values = L.measurements(nll, answers, True)
    assert torch.allclose(
        sum(L.measurements(c, answers[:4], True) for c in nll.split(10)), values
    )
    assert L.measurements(nll, answers, False)[1:4].tolist() == [0, 0, 0]
    assert values[0].item() == pytest.approx(
        sum(q.mean().item() for q in nll.split(list(map(len, answers))))
    )
    assert values[1].item() == pytest.approx(
        -4
        * sum(
            math.log(4 / sum(math.exp(x) for x in q)) for q in nll[idx].reshape(-1, 4)
        )
    )
    assert L.positions([[1], [1], [2, 1], [2, 1]]) == [0, 1, 2, 4]


def test_reject_mismatch_and_incomplete_units():
    with pytest.raises(ValueError):
        L.positions([[2], [2]])
    with pytest.raises(ValueError):
        L.positions([[2], [1], [2], [2]])
    with pytest.raises(ValueError):
        L.positions([[2]] * 4)
    with pytest.raises(ValueError):
        L.difficulty(torch.ones(3, 2))
    assert L.lr(64, 1536) == pytest.approx(3e-5)
    assert L.lr(1536, 1536) == pytest.approx(3e-6)
