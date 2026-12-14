import numpy as np
import torch
import pytest

from research import stream_visible_training as train
from research import stream_visual_pretraining as base
from research import stream_visual_dialogue as d
from radial import stream_visible_reply as pen
from radial.stream_visual_encoder import Names


def fixture():
    torch.manual_seed(41923)
    config = pen.Configuration(
        page=pen.Page(depth=2, restore=48, channels=12, hidden=88, heads=3),
        depth=3,
        width=32,
        hidden=96,
        heads=2,
        pointer=16,
        groups=24,
        distance=5,
    )
    features = base.Images(
        dict(keys=torch.tensor([65, 97, 1000000]), canonical=torch.rand(3, 384)),
        torch.rand(4, 6, 384),
        torch.randint(0, 6, (10, 2)),
        torch.device("cpu"),
    )
    x = np.array(
        [
            [d.END + 1, d.END + 2, 1000000, 65, 97, 65, d.END, d.END + 3],
            [d.END + 1, d.END + 2, 97, 65, d.END, d.END + 3, d.PAD, d.PAD],
        ],
        np.int32,
    )
    y = np.array(
        [
            [[1, 0, 2, 4], [0, 65, 0, 0], [2, 0, 0, 0], [5, 0, 0, 0]],
            [[0, 97, 0, 0], [1, 0, 2, 2], [0, 65, 0, 0], [2, 0, 0, 0]],
        ],
        np.int32,
    )
    return pen.Writer(config), Names().eval().requires_grad_(False), features, x, y


def test_gradients_and_feedback():
    core, names, views, x, y = fixture()
    batch = train.observe(x, y, views, 9, mode="typed", training=False)
    assert batch.roles.tolist() == [[2, 3, 0, 0, 0, 0, 1, 4], [2, 3, 0, 0, 1, 4, 16, 16]]
    assert not batch.pixels[batch.roles != 0].any()
    assert torch.equal(batch.history.ink[0, 1, 0], batch.pixels[0, 2, 128:])
    assert torch.equal(batch.history.ink[0, 1, -1], batch.pixels[0, 4, 128:])
    assert torch.equal(batch.history.ink[0, 2, 0], batch.ink[0, 1])
    assert batch.history.width.tolist() == [[0, 3, 1, 0], [0, 1, 1, 1]]
    cost, record = train.objective(core, names, batch)
    assert 0 < cost < 200 and record.isfinite().all()
    counts = train.summary(record)["observations"]
    assert [counts[k] for k in ("valid", "labels", "selections", "closes", "glyphs")] == [7, 3, 2, 2, 7]
    cost.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in core.parameters())
    assert all(p.grad is None for p in names.parameters())
    assert core.paint.paint[0].weight.grad.norm() > 0
    assert core.page.layers[0].qkv.weight.grad.norm() > 0
    assert core.slots.weight.grad.norm() > 0
    assert sum(p.numel() for p in core.parameters()) == core.sizes()["total"]


def test_optical_only_and_shift():
    core, names, views, x, y = fixture()
    x[0, 2] = 700000
    with pytest.raises(RuntimeError):
        train.observe(x, y, views, 8)
    x[0, 2] = 1000000
    a = train.observe(x, y, views, 72)
    b = train.observe(x, y, views, 72)
    assert torch.equal(a.history.ink, b.history.ink) and torch.equal(a.pixels, b.pixels)
    x[1, 3] = 1000000
    y[0, 1, 1] = 97
    c = train.observe(x, y, views, 72)
    left = core(a.pixels, a.roles, a.history, a.first)
    right = core(c.pixels, c.roles, c.history, c.first)
    for u, v in zip(left, right, strict=True):
        assert torch.equal(u[0, :2], v[0, :2])


def test_blank_dialogue():
    net, names, views, x, y = fixture()
    x[:, 2:5] = d.END + 2
    x[:, 5] = d.END + 3
    y[:, :2] = np.array([3, 0, 0, 0])
    loss, _ = train.objective(net, names, train.observe(x, y, views, 3))
    loss.backward()
    assert 0 < loss < 200 and all(p.grad.isfinite().all() for p in net.parameters())
