import numpy as np
import pytest
import torch
from research.paired_letters import free, seal
from test_paired_letters import fixture


def test_complete_closed_and_offered_comparisons():
    net, books, fields = fixture()
    net.eval()
    nets = [net, net]
    for f, b in enumerate(books):
        closed, gate, d = free.predict(nets, books, f, fields.numpy())
        assert closed.shape == (8, 9, 4)
        assert np.array_equal(closed[:, 2], closed[:, 6])
        assert np.array_equal(closed[:, 4], closed[:, 7])
        info = free.verify(d[:, 0])
        assert info["max_log_error"] < 1e-4
        slots = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3, -1, -1]] * 8)
        items = b.words[slots]
        items[:, 8:] = 1
        answers, g, scores = free.predict(
            nets, books, f, fields.numpy(), (items.numpy(), slots.numpy())
        )
        assert np.array_equal(answers, closed) and np.array_equal(gate, g)
        checked = seal.geometry(d, scores)
        assert checked["updated"]["members"] == 64
        assert checked["old"] == checked["updated"]
        present = ((items < b.classes) & (items > 0)).all(-1).numpy()
        known = slots.numpy() >= 0
        picks = scores.argmax(2)
        assert seal.confirm(scores, picks, present, known, g) < 1e-10
        bad = picks.copy()
        bad[0, 4] = (bad[0, 4] + 4) % 8
        with pytest.raises(ValueError):
            seal.confirm(scores, bad, present, known, g)
        scores[0, 6, 0] -= 1
        with pytest.raises(ValueError):
            seal.geometry(d, scores)


def test_finite_precision_may_reverse_small_gap_but_not_large_one():
    a = torch.tensor([[0.0, 0.0000001], [1.0, 0.0]], dtype=torch.float64)
    b = a.clone()
    c = torch.tensor([[0.0000002, 0.0000001], [0.98, 0.0]], dtype=torch.float64)
    d = free.measure(a, b, c).numpy()
    info = free.verify(d)
    assert info["disagree"] == 1 and info["certified"] == 1
    d[1, 4] = 1
    with pytest.raises(ValueError):
        free.verify(d)
