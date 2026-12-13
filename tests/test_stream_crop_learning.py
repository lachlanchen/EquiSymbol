"""Compare mixed loss to explicit normalized scores on real, padded tensor layouts."""

from copy import deepcopy
from hashlib import sha256
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from research.train_stream_crop_learning import CropLayer, Windows, mixed_loss, schedule, extend, source


def test_order_is_six_disjoint_permutations():
    rows = [
        dict(partition="fit", offset=0, n=322),
        dict(partition="validation", offset=322, n=80),
        dict(partition="fit", offset=402, n=192),
    ]
    idx = schedule.windows(rows, "fit")
    assert idx.tolist() == [[0, 192], [192, 130], [402, 192]]
    h = sha256()
    z = np.zeros((6, 3))
    for e, ids in schedule.epochs(idx):
        schedule.trace(h, e, ids)
        z[e, ids] += 1
    assert np.all(z == 1)


@pytest.mark.parametrize("tone", [False, True])
def test_trained_positions(tone):
    torch.manual_seed(345)
    target = torch.randint(0, 36, (27,))
    data = torch.randn(27, source.WIDTH) / 12
    w = Windows([[0, 8], [8, 19]], data, target)
    x, keep, y = w.choose(range(2))
    assert torch.equal(y[keep], target) and int(y.ne(-100).sum()) == 27
    assert torch.count_nonzero(x[~keep]) == 0
    net = CropLayer(36, tone)
    table = torch.randn((36, 128)) / 60
    old = torch.randn(2, 11, 384) / 11
    mask = torch.ones(2, 11, dtype=torch.bool)
    small = torch.randn(3, 1, 384) / 13
    g = torch.randint(0, 36, (25,))
    ref = deepcopy(net)
    loss, z, _ = mixed_loss(net, table, (x, keep, y), (old, mask, small, g, None), fast=False)
    assert int(z[-1]) == 52
    loss.backward()
    logits = torch.cat(
        (
            ref(x, table, keep)[keep],
            ref(extend(old), table, mask).flatten(0, 1),
            ref(extend(small), table)[:, 0],
        )
    )
    baseline = F.cross_entropy(logits, torch.cat((target, g)))
    baseline.backward()
    torch.testing.assert_close(loss, baseline)
    for a, b in zip(net.parameters(), ref.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, rtol=5e-5, atol=5e-7)
    if tone:
        assert int(torch.count_nonzero(net.tone.weight.grad)) == 2304
