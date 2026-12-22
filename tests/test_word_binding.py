"""Full assignment, interventions and training with anonymous pixels."""

import itertools
from PIL import Image
import numpy as np
import torch
from equisymbol.visual_dialogue import binding_eyes as v, word_binding as w, ink


def test_questions():
    for plain in [
        "which word is in red?",
        "where is the green box?",
        "what are the numbers on this sign?",
    ]:
        picture = ink.compose(ink.typeset(plain))
        tiles, boxes, n = v.windows(picture)
        assert len(plain.split()) == n, (plain, boxes)
        assert all(a.shape == (32, 128) for a in tiles)
        assert v.windows(picture.convert("L").point(lambda k: 255 - k))[1:] == (
            boxes,
            n,
        )
    assert v.windows(Image.new("RGB", (12, 15), "white")) == ([], [], 0)
    assert v.windows(ink.compose(ink.typeset("which word " * 20)))[-1] == 40


def test_geometry():
    x = Image.new("RGB", (12, 17), "blue")
    xy = np.asarray([[0, 0, 12, 17], [2, 3, 4, 7]])
    s = v.geometry(x, xy, np.array([0.99, 0.7]))
    assert s.shape == (2, v.SPACE) and s[0, 12] == 1
    np.testing.assert_allclose(s[0, :4], [0, 0, 1, 1])
    assert v.reading([4, 13, 37, 9]) == ("4d", "end")
    assert v.reading([36, 1]) == ("�1", "limit")


def test_occupancy():
    torch.manual_seed(8)
    a = torch.randn(1, 4, 3)
    a[:, :, 2] = -torch.inf
    e = torch.randn(1, 4, 3, 3)
    b = torch.randn(1, 3)
    z, p = w.partition(a, e, diagnose=True)
    assert (z + 1.0e-6 >= w.partition(a, e, mean=True)).all()
    for i in range(3):
        num = 0.0
        den = 0.0
        u = torch.zeros(4, 4)
        for row in itertools.product([0, 1, 3], repeat=4):
            v1 = 1.0
            v2 = 1.0
            for r, j in enumerate(row):
                if j < 3:
                    v1 *= (a[0, r, j] + e[0, r, i, j]).exp().item()
                    v2 *= a[0, r, j].exp().item()
            num += v1
            den += v2
            for r, j in enumerate(row):
                u[r, j] += v1
        torch.testing.assert_close(u / num, p[0, :, i])
        np.testing.assert_allclose(z.exp()[0, i].item(), num / den, rtol=2.0e-6)
    delete = w.remove_one(z + b, p)
    for k in range(3):
        new = a.clone()
        new[:, :, k] = -torch.inf
        torch.testing.assert_close(
            delete[:, :, k].softmax(-1), (b + w.partition(new, e)).softmax(-1)
        )


def sample():
    torch.manual_seed(3)
    b, n, m = 3, 6, 7
    return (
        torch.rand(b, n, v.VISUAL + v.SPACE) * 0.1,
        torch.rand(b, m, v.VISUAL) * 0.1,
        torch.tensor([6, 5, 4]),
        torch.tensor([4, 3, 0]),
        torch.tensor([1, 0, 3]),
        torch.tensor([0.33, 0.75, 0.0]),
        torch.tensor(
            [[1, 0, 1, 0, 1, 1], [0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0]]
        ).bool(),
        torch.randn(b, w.DIM),
    )


def test_blinding_and_masking():
    pack = sample()
    model = w.Learner().eval()

    def read(scene, table, n, m):
        score, _, a, _, h, q = model.choice(scene, table, n, m, features=True)
        return score, model.predict(a, h, q, pack[6])

    x, y = read(*pack[:4])
    new = pack[0].clone()
    new[~pack[6]] = torch.rand_like(new[~pack[6]]) * 0.3
    u, b = read(new, *pack[1:4])
    torch.testing.assert_close(y, b, atol=1.0e-6, rtol=0.0)
    assert not torch.allclose(x, u)
    assert torch.isneginf(x[2, 4:]).all()
    table = torch.rand_like(pack[1])
    z, _ = read(pack[0], table, *pack[2:4])
    torch.testing.assert_close(x[2], z[2])
    torch.testing.assert_close(
        model.choice(*pack[:3], pack[3] * 0),
        model.choice(pack[0], torch.zeros_like(table), pack[2], pack[3] * 0),
    )


def test_train():
    pak = sample()
    model = w.Learner()
    for mode in ("binding", "mean", "selection", "shuffle", "blind"):
        model.zero_grad(set_to_none=True)
        loss, info = model(*pak, mode)
        loss.backward()
        assert info.isfinite().all()
        assert all(p.grad.isfinite().all() for p in model.choice.parameters())
        assert all(
            (p.grad is None) == (mode in ("selection", "blind"))
            for p in model.predict.parameters()
        )
