import math
import numpy as np
from PIL import Image
import torch
import pytest
from equisymbol.visual_dialogue import visual_subject as v, ink
from research.visual_quotation import prepare as p


def test_interval_mode_and_occupancy():
    r = np.random.default_rng(118)
    for n in range(1, 10):
        a, b, h = torch.tensor(
            r.integers(-3, 4, (3, n)), dtype=torch.float64, requires_grad=True
        ).unbind()
        ev = {
            (i, j): (a[i] + b[j] + h[i : j + 1].sum()).item()
            for j in range(n)
            for i in range(j + 1)
        }
        top = max(ev, key=ev.__getitem__)
        assert v.interval(a.tolist(), b.tolist(), h.tolist()) == (*top, ev[top])
        A, B = v.factors(a, b, h)
        total = sum(map(math.exp, ev.values()))
        P = A.exp().cumsum(0)
        Q = B.exp().flip(0).cumsum(0).flip(0)
        z = (P * B.exp()).sum()
        assert z.item() == pytest.approx(total)
        derivative = torch.autograd.grad(z.log(), h)[0]
        torch.testing.assert_close(derivative, P * Q / z)
        for pos in range(n):
            gold = sum(math.exp(e) for (i, j), e in ev.items() if i <= pos <= j)
            assert math.isclose((derivative[pos] * total).item(), gold)
    assert v.interval([0] * 2, [0] * 2, [0] * 2) == (0, 0, 0.0)
    with pytest.raises(ValueError):
        v.interval([float("nan")], [1], [1])


@pytest.mark.parametrize("word", ["水", "flagship", "ill-fitting"])
@pytest.mark.parametrize("serif,damage", [(True, 17), (False, 0), (False, 8)])
def test_strokes_are_in_input_order(word, serif, damage):
    left = "Could you please look that up for me? 查字典，"
    text = left + word + " 是什么意思？"
    image = ink.snapshot(text, serif=serif, damage=damage)
    x, c, b, d = p.painted(text, len(left), len(word), serif, damage, inspect=True)
    assert d == ink.visual_hash(image)
    g = np.full((v.ROWS * v.COLS, 3), -24, dtype=np.float32)
    for a, y, k in c:
        u = int(a / v.SIZE_X)
        r = int(y / v.SIZE_Y)
        g[r * v.COLS + u] = [8, a / v.SIZE_X - u - 0.5, y / v.SIZE_Y - r - 0.5]
    sites = v.find_sites(g)
    np.testing.assert_allclose(np.array(sites)[:, :2], c[:, :2], atol=0.001)
    assert b[1] - b[0] + 1 == len(word)
    if len(word) > 1:
        ans = v.resolve(
            image, sites, c[:, 2].astype(int), list(range(b[0], b[1] + 1)), None, (1, 1)
        )
        assert ans.title == word and len(ans.centres) == len(word)
    assert np.array_equal(x, v.field(image)[0])


def test_geometry_is_visual():
    a = ink.snapshot("Which character is that?")
    b = a.convert("RGBA")
    a.info["comment"] = "bad text"
    np.testing.assert_array_equal(v.field(a)[0], v.field(b)[0])
    with pytest.raises(ValueError):
        v.field(Image.new("RGB", (3, 4)))
    with pytest.raises(ValueError):
        v.find_sites(np.zeros((32, 3)))
    assert not v.find_sites(np.full((v.ROWS * v.COLS, 3), -2.0))
    assert (
        v.resolve(a, [(10, 10, 0), (30, 10, 1)], [v.HAN, 0], [0, 1], None, (1, 1)).title
        is None
    )


def test_batched_optics():
    torch.manual_seed(73)
    m = v.Locator()
    a, b = 2, 21
    pic = torch.randint(0, 255, (a, v.HEIGHT, v.WIDTH), dtype=torch.uint8)
    index = torch.arange(b).expand(a, b)
    valid = index < 16
    det, g, off, u, w, h = m(pic, index, valid)
    assert g.shape == (a, b, v.CLASSES)
    energy = sum(t.float().square().mean() for t in (det, g, off, u, w, h))
    energy.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    assert sum(p.numel() for p in m.parameters()) == 1712478
