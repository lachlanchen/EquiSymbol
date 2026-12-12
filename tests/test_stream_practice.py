import numpy as np
import torch
from research.train_stream_practice import agreement, schedule, distill, metrics
from research.stream_practice import lookup_tables


def test_both_views_and_sources():
    y = np.repeat(np.arange(308), [1, 2, 3, 2] * 77)
    a, b, turn = schedule({"partition": 151}, y, 40)
    assert (y[a] < 151).all()
    assert np.array_equal(a[:, :32], b[:, :32])
    assert (y[b[:, 32:128]] >= 151).all()
    for v in [a, b]:
        for row in v:
            assert len(set(y[row])) == 128
        p, q = np.split(v, 2, axis=-1)
        assert np.array_equal(y[p], y[q])
        assert np.all((p == q) == (y[p] % 4 == 0))
    assert (np.roll(turn, 128, axis=1) == turn).all()


def test_different_widths_and_missing_class():
    torch.manual_seed(9)
    h = torch.randn(256, 16, dtype=torch.float64, requires_grad=True)
    k = torch.cat((h.detach(), torch.zeros_like(h)), 1)
    assert distill(h, k).abs() < 1e-10
    assert abs(float(agreement(h, k + 1))) < 1e-10
    penalty = distill(h, k.flip(0))
    assert float(penalty.detach()) > 0.8
    penalty.backward()
    assert h.grad.isfinite().all() and h.grad.abs().sum() > 0


def test_different_pictures_complete_choice():
    labels = np.repeat(np.arange(206), 2)
    a = lookup_tables([{"label": str(k)} for k in labels], 99, 2)
    assert len(a) == 412 and (a[:, 19] == 0).sum() == 206
    for row in a:
        assert len(set(row[:17])) == 17
        assert labels[row[row[17] * 2]] == labels[row[16]]
        assert len(set(labels[row[:16]])) == 16
    z = torch.eye(206)[labels]
    assert metrics(z, torch.tensor(a))["right"] == 412
