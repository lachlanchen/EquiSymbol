import torch
from research.detector_transfer import train


def test_reciprocal_box():
    g = torch.tensor(
        [
            [
                [0.5, 0.5, 0.2, 0.1, 0.0],
                [0.52, 0.5, 0.2, 0.1, 0.0],
                [0.2, 0.1, 0.1, 0.05, 0.0],
            ]
        ]
    )
    p = torch.tensor([[[0.519, 0.5, 0.21, 0.101, 0.0], [0.7, 0.7, 0.1, 0.1, 0.0]]])
    a, b = train.choose(g, p)
    assert b.tolist() == [[False, True, False]]
    assert (
        torch.equal(a[0, 0], g[0, 0])
        and torch.equal(a[0, 1], p[0, 0])
        and torch.equal(a[0, 2], g[0, 2])
    )


def test_keep_actual_label_with_shift():
    g = torch.tensor(
        [
            [
                [0.5, 0.5, 0.2, 0.1, 0.0],
                [0.85, 0.6, 0.2, 0.1, 0.0],
                [0.1, 0.1, 0.1, 0.05, 0.0],
            ]
        ]
    )
    p = torch.tensor([[[0.521, 0.5, 0.21, 0.101, 0.0], [0.7, 0.7, 0.1, 0.1, 0.0]]])
    x = torch.arange(160 * 320).view(1, 1, 160, 320).byte()
    rows = [
        dict(
            candidates=[
                dict(geometry=g[0, i].tolist() if i < 2 else None, amount=str(i + 1))
                for i in range(3)
            ]
        )
    ]
    orig, words = train.strips.actual(x, rows)
    crop, labels, n = train.training_strips(x, rows, g, p)
    assert n == 1 and labels == words == ["1", "2"]
    assert torch.equal(crop[1], orig[1]) and not torch.equal(crop[0], orig[0])
