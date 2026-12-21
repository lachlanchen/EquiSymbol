"""No archive access. Geometric, carrier and objective checks."""

from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest
import torch

from equisymbol.visual_dialogue import ink_context as ctx, visual_quote as v, ink_slots
from research.ink_in_context import press, features, fit, teacher


def test_grid_clamps_and_averages():
    A = ctx.sampling((60, 30), (3, 6), ((0, 0), (59, 29), (19, 14)))
    torch.testing.assert_close(A.sum(-1), torch.ones(3))
    z = A.reshape(3, 3, 6)
    assert z[0, 0, 0] == 0.625 and z[1, 2, 5] == 0.625
    assert z[2, 1, 1] == pytest.approx(0.5 * 0.55 * 0.95 + 0.5 / 9)
    assert (A >= 0).all()
    with pytest.raises(ValueError):
        ctx.sampling((60, 30), (3, 6), ((60, 0),))


def test_averaging_characters_is_not_averaging_area():
    page = SimpleNamespace(
        boxes=[(0, 0, 10, 10), (10, 0, 30, 10), (5, 0, 15, 10)],
        image=Image.new("RGB", (30, 10)),
    )
    A = teacher.boxes(page, [(0, 2), (2, 3)], (1, 2, 6))
    torch.testing.assert_close(A[0], torch.tensor([0.5, 0.25, 0.25]))
    torch.testing.assert_close(A[1], torch.tensor([0.5, 0.5, 0.0]))
    assert not A[2:].count_nonzero()


def test_hide_and_return_are_separate():
    a = np.zeros((32, 80), dtype="uint8")
    a[5:26, 0:5] = 222
    a[5:26, 42:47] = 222
    a[5:26, 73:78] = 222
    b = a.copy()
    a[6:24, 6:14] = 123
    b[7:22, 10:25] = 90
    a[8:24, 59:64] = 50
    b[8:24, 59:64] = 50

    def prep(z, rect):
        im = Image.fromarray(255 - z)
        marks = [
            dict(rect=r, key=press.signature(press.chip(z, r)))
            for r in (rect, (59, 8, 64, 24))
        ]
        data = features.prepared(im, marks)
        slots = tuple(ink_slots.Slot(m["rect"], (5, 26), 1.0) for m in marks)
        packet = ctx.Quotation(slots, ink_slots.glyphs(im, slots), 0, (-0.1, -2.35))
        return data, packet

    (x, p), s = prep(a, (6, 6, 14, 24))
    (y, r), t = prep(b, (10, 7, 25, 22))
    assert x.tobytes() == y.tobytes() and p == r and len(r) == 2
    assert s.answer.cells[0].pixels()[0, 0, 0] == 132
    assert t.answer.cells[0].pixels()[0, 0, 0] == 165
    assert s.answer.cells[0].text is None
    assert all(c.suggested is None for c in t.available.cells)


def test_empty_and_tied_proposals():
    net = v.Head(width=9, features=5)
    q, k = torch.ones(1, 1, 9), torch.ones(1, 4, 9)
    assert ctx.choose(net, q, k)[0] == 0
    with pytest.raises(ValueError):
        ctx.choose(net, q, k[:, :0])
    from threading import Lock

    reader = ctx.Reader(SimpleNamespace(lock=Lock()), None, None)
    blank = reader.read(Image.new("L", (62, 48), 255), "Which?")
    assert blank.pick is None and len(blank.answer) == 0


@pytest.mark.parametrize("mode", fit.MODES)
def test_independent_gradients(mode):
    torch.manual_seed(412)
    net = v.Head(width=9, features=5)
    q = torch.randn(2, 2, 9)
    k = torch.randn(2, 2, 4, 9)
    valid = torch.arange(4) < torch.tensor([[3], [4]])
    target = torch.randn(2, 4, 9)
    labels = torch.tensor([[1, 2], [0, 2]])
    got, n = fit.objective(net, (q, k, valid, labels, target), mode)
    refs = []
    hits = 0
    for i, a in enumerate((3, 4)):
        for j in range(2):
            lp = net(
                q[i : i + 1, j : j + 1], k[i : i + 1, j, :a], valid[i : i + 1, :a]
            )[0, 0]
            y = labels[i, j].item()
            hits += int(lp.argmax() == y)
            truth = target[i, y]
            refs.append(
                -lp[y]
                if mode == "place"
                else sum(lp[z].exp() * (target[i, z] - truth) for z in range(a))
                .square()
                .mean()
            )
    wanted = torch.stack(refs).mean()
    assert hits == n.item()
    torch.testing.assert_close(got, wanted)
    grads = torch.autograd.grad(got, net.parameters())
    reference = torch.autograd.grad(wanted, net.parameters())
    for x, y in zip(grads, reference, strict=True):
        torch.testing.assert_close(x, y, atol=2e-5, rtol=1e-4)
