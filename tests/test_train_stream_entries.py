"""Test loss definitions and the two physical perturbations before training."""

import torch
from research.train_stream_entries import network, update, targets, degrade, rotate_boxes, loss_words
from radial.stream_entry_vision import parameters


def test_deformation():
    x = torch.zeros(1, 1, 250, 150)
    x[:, :, 100:115, 52:87] = 1
    boxes = torch.tensor([[[52 / 150, 100 / 250, 87 / 150, 115 / 250] * 2]])
    for _ in range(10):
        y, aff = degrade(x, (0.10, 0.10, 0.15, 0.20))
        box = rotate_boxes(boxes, aff)[0, 0]
        iy, ix = torch.where(y[0, 0] > 0.42)
        found = torch.tensor(
            [ix.min() / 150, iy.min() / 250, (ix.max() + 1) / 150, (iy.max() + 1) / 250]
        )
        assert (found - box[:4]).abs().max() < 0.012


def test_peak():
    a = torch.tensor([[[0.09, 0.361, 0.23, 0.39, 0.27, 0.366, 0.8, 0.405], [-1] * 8]])
    goal, here, actual = targets(a)
    assert here.sum() == 1
    assert here.nonzero()[0, 1] == int((0.361 + 0.0075) * 256)
    torch.testing.assert_close(actual[here][0], a[0, 0])
    assert float(goal.max()) == 1


def test_match():
    # Treat duplicates of one heading as aliases instead of false negatives.
    labels = torch.tensor([[1, 2, 3], [1, 2, 3], [6, 1, 3]])
    x = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    z = torch.cat([x, x], 0)
    logits = torch.zeros(6, 3, 27)
    a, b = loss_words(z, logits, labels)
    assert abs(float(b[0]) - 2 / 3 * torch.log(torch.tensor(2.0)).item()) < 1e-5
    logits.scatter_(2, labels.repeat(2, 1)[:, :, None], 10.0)
    assert loss_words(z, logits, labels)[0] < a


def test_update_dry():
    imgs = torch.randint(256, (2, 1024, 640), dtype=torch.uint8)
    rows = torch.tensor([[[0.09, 0.361, 0.23, 0.39, 0.27, 0.366, 0.8, 0.405], [-1] * 8]] * 2)
    words = torch.randint(256, (4, 3, 32, 160), dtype=torch.uint8)
    truth = torch.randint(27, (4, 18))
    for arm in ("balanced", "free", "locator"):
        m = network(arm)
        data = (imgs, rows) if arm == "locator" else (words, words, truth)
        loss, avg = update(m, data, 1, 2, arm)
        assert avg.isfinite().all()
        loss.backward()
        assert parameters(m) > 10
        assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
