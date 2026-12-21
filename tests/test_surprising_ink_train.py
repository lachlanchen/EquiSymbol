import pytest
import numpy as np
import torch
from research.surprising_ink import train as fit
from equisymbol.visual_dialogue.gap_reader import GapReader, Shape


def test_data_schedule_reproduced():
    d = torch.tensor(
        [
            [1, 4, 2, 3, 1, 4],
            [0, 1, 5, 5, 5, 5],
            [2, 2, 2, 2, 2, 2],
            [4, 4, 2, 3, 2, 5],
        ],
        dtype=torch.int,
    )
    z, summary = fit.draw(d, [2, 2], 123, 1980, batch=4, take=2, pad=5)
    x, again = fit.draw(d, [2, 2], 123, 1980, batch=4, take=2, pad=5)
    assert torch.equal(z, x) and summary == again
    assert (
        z[:, :2, 0].max() < 2 and z[:, 2:, 0].min() >= 2 and summary["selected"] == 984
    )
    assert (z[:, :, 2] != z[:, :, 3]).all()
    ink = torch.arange(2 * 5 * 20 * 20, dtype=torch.uint8).reshape(2, 5, 20, 20)
    for q in z:
        x, mask, pos, target = fit.example(q, d, ink, 5)
        assert not (target == 5).any()
        for j, row in enumerate(q):
            for k, p in enumerate(pos[j]):
                assert torch.equal(ink[row[1], target[j, k]], x[j, p])
    with pytest.raises(ValueError):
        fit.draw(d, [2, 2], 10, 0, take=3, pad=5)


def test_control_has_same_filter_and_targets():
    net = GapReader(Shape(width=32, heads=4, blocks=1, hidden=64, classes=67))
    flat = [p for g in fit.groups(net) for p in g["params"]]
    assert sum(p.numel() for p in flat) == sum(p.numel() for p in net.parameters())
    assert np.all(fit.permutation("trial", 67) == fit.permutation("meaning", 67))
    a = fit.permutation("permutation", 67)
    assert a[0] == 0 and sorted(a) == list(range(67)) and (a != np.arange(67)).any()
    assert fit.rate(1) == 0.0008 / 512 and fit.rate(512) == 0.0008
    assert fit.rate(fit.UPDATES) == 0.00008
    assert fit.rate(513) < fit.rate(512)
    weights = fit.fingerprint(net)
    x = torch.randint(0, 255, (4, 24, 20, 20), dtype=torch.uint8)
    criterion = net(x, torch.zeros(4, 24, dtype=torch.bool)).square().mean()
    criterion.backward()
    assert all(v.grad is not None and v.grad.abs().sum() > 0 for v in flat)
    torch.optim.AdamW(fit.groups(net), lr=0.0008).step()
    assert weights != fit.fingerprint(net)
