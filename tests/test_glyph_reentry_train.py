import math

import numpy as np
import torch
import pytest

from equisymbol.visual_dialogue import word_vision as m
from research.glyph_reentry import dataset, objective as o, train


def test_coverage():
    p = train.CONFIG["matcher"]
    for k in (449, 896):
        order = train.choose(k, p)
        np.testing.assert_array_equal(order, train.choose(k, p))
        assert order.shape == (p.epochs * 2, p.batch)
        for epoch in order.reshape(p.epochs, -1):
            assert set(epoch.tolist()) == set(range(k))
            assert list(epoch[:k].argsort().shape) == [k]
            assert len(np.unique(epoch[:k])) == k
    assert train.rate(p, 1, 1000) < p.peak
    assert train.rate(p, 55, 1000) == pytest.approx(p.peak)
    assert train.rate(p, 1000, 1000) == pytest.approx(p.peak * 0.025)


def test_footprint():
    areas = dataset.centers(
        dict(
            plane=[0, 160, 640, 320], size=[80, 40], labels=[dict(box=[10, 20, 30, 31])]
        )
    )
    np.testing.assert_equal(areas, [[160, 364, 160, 88]])
    lab = torch.tensor(
        [
            [
                [0.0, 0.0, 2.0, 4.0],
                [31.0, 7.0, 2.0, 4.0],
                [0.0, 0.0, 0.0, 0.0],
                [16.0, 16.0, 4.0, 8.0],
                [9.0, 32.0, 1.0, 1.0],
            ]
        ]
    )
    heat, addr, off, span, valid = o.site_targets(lab, 8, 8)
    assert (
        valid.tolist() == [[True, True, False, True, False]]
        and int((heat == 1).sum()) == 3
    )
    assert addr[0, 3] == 36 and addr[0, 1] == 15 and off[0, 1].tolist() == [0.75, 0.75]
    assert heat[0, 0] == 1 and heat[0, 63] < 0.2
    assert o.rectangular_iou(off, span, off, span)[valid].min() == 1
    raw = torch.zeros((1, 8, 8, 5), requires_grad=True)
    obj, _ = o.localization(raw, lab)
    obj.backward()
    assert (
        raw.grad.isfinite().all()
        and raw.grad[0, 0, 0, 0] < 0
        and raw.grad[0, 7, 7, 0] > 0
    )


def test_aliased_contrast():
    a = torch.eye(3)[[0, 0, 1, 2]]
    cls = torch.tensor([3, 3, 4, 8])
    loss, hits = o.align(a, a, cls)
    assert loss < 1.0e-6 and hits == 1
    reverse = o.align(a.flip(0), a, cls)
    assert reverse[0] > 20 and reverse[1] == 0
    assert o.align(a, a, torch.arange(4))[0] == pytest.approx(
        0.5 * math.log(2), abs=1.0e-6
    )
    assert torch.allclose(a @ a.T, (cls[:, None] == cls[None, :]).float())


def test_geometry():
    u = m.simplex()
    want = (torch.eye(m.CLASSES) * m.CLASSES - 1) / (m.CLASSES - 1)
    torch.testing.assert_close(u @ u.T, want, atol=1e-6, rtol=0)
    assert dataset.auxiliaries("a5日").tolist() == [10, 5, 36, 37] + [-100] * 12
    assert (dataset.auxiliaries("5" * 17) == 5).all()


def test_both_steps():
    torch.manual_seed(167)
    torch.set_num_threads(1)
    n = 4
    ids = torch.arange(n)
    lab = torch.tensor([[[55.0, 56.0, 4.0, 9.0], [25.0, 22.0, 10.0, 16.0]]] * n)
    for tag in ("detector", "matcher"):
        model = m.build(tag).to(memory_format=torch.channels_last).train()

        def pixels(*x):
            return torch.randint(256, (n, 1, *x), dtype=torch.uint8)

        if tag == "detector":
            loss, stats = o.detect(model, (pixels(96, 96), lab), ids)
        else:
            image = pixels(32, 128)
            code = model(image)
            torch.testing.assert_close(code.norm(dim=-1), torch.ones(n))
            assert code.shape == (n, m.DIM)
            loss, stats = o.match(
                model,
                (
                    image,
                    pixels(32, 128),
                    ids[:, None].expand(n, 4),
                    torch.zeros((n, m.SLOTS), dtype=torch.long),
                ),
                ids,
            )
        loss.backward()
        assert (
            stats.shape == (4,)
            and torch.isfinite(stats).all()
            and float(loss.detach()) > 0
        )
        assert all(
            p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
        )
        update, done = train.shadow(model, 0.5)
        update()
        assert train.fingerprint(done()) == train.fingerprint(model.state_dict())
