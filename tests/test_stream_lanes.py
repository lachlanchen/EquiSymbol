import pytest
import torch
import numpy as np
from radial.stream_lanes import pack, restore, phases, offsets, reader, combine
from radial.stream_glance import Selector, SIDE, AREA
from radial.stream_image_pointer import Page


def test_schedule():
    plan = phases(14830)
    assert plan == phases(14830) and len(plan) == 14830
    assert all(set(plan[i : i + 4]) == set(range(4)) for i in range(0, len(plan) - 3, 4))
    with pytest.raises(ValueError):
        offsets(4)
    with pytest.raises(ValueError):
        offsets(True)


@pytest.mark.parametrize("s", range(4))
def test_boundaries_and_adjoint(s):
    for w in (4, 80, 964):
        a = torch.arange(w * 3, dtype=torch.float32).reshape(1, w, 3).requires_grad_()
        on = torch.arange(w)[None, :] < w - 1
        x, mask = pack(a, on, s)
        assert x.shape[1] == w // 4 + bool(s)
        assert torch.equal(x.reshape(-1, 3)[s : s + w], a[0])
        assert mask.sum() == (w - 1 + s + 3) // 4
        y = restore(x, s, w)
        assert torch.equal(y, a)
        y.square().sum().backward()
        assert torch.equal(a.grad, 2 * a)


def test_zero_and_reversed_lane():
    torch.manual_seed(2028)
    a = Selector("shift").eval()
    b = reader().eval()
    b.load_state_dict(a.state_dict(), strict=True)
    assert a.dimensions() == b.dimensions()
    keys = torch.randint(1, 100, (3, 20))
    page = Page(
        keys, torch.randint(0, 255, (3, 20, SIDE)), None, torch.tensor([[3, 10], [4, 15], [2, 18]])
    )
    bank = torch.rand(100, AREA)
    raw = a(page, bank)

    def grad(net):
        y = net(page, bank)
        vals = y[y.isfinite()]
        return y, torch.autograd.grad(vals.sum(), tuple(net.parameters()))

    ya, ga = grad(a)
    yb, gb = grad(b)
    assert torch.equal(ya, yb) and all(torch.equal(x, y) for x, y in zip(ga, gb))
    for s in (1, 2, 3):
        b.field.origin = s
        y = b(page, bank)
        assert torch.equal(raw.isfinite(), y.isfinite()) and not torch.equal(raw, y)
        other = keys.clone()
        other[0, 13:] = 0
        assert torch.equal(y[0], b(page._replace(source=other), bank)[0])


def test_mixture_and_margin():
    a = np.array([[0.0, -1.0], [-1.0, 0.0], [-1.0, 0.0], [0.0, -1.0]])
    stats, logp = combine(a)
    assert stats["pooled"] == 0 and not stats["certified"]
    assert abs(logp[0] + np.log(2.0)) < 1e-15
    rng = np.random.default_rng(937)
    for n in (1, 2, 45):
        for _ in range(40):
            y = rng.normal(size=(4, n)) * 8
            h, m = combine(y)
            assert not h["certified"] or h["three"] == h["pooled"]
            assert h["js_bits"] <= 2.0000001
            z = np.exp(y)
            np.testing.assert_allclose(np.exp(m), (z / z.sum(1, keepdims=True)).mean(0))
            for k in (1, 2, 3):
                np.testing.assert_array_equal(m, combine(np.roll(y, k, axis=0))[1])
    assert combine(np.array([[0.0, -10000.0]] * 3 + [[-10000.0, 0.0]]))[0]["certified"]
    with pytest.raises(ValueError):
        combine(np.ones((5, 4)))
