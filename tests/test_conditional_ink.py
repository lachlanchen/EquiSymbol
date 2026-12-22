"""No protected examples. A complete finite-gradient pass and an image-only check."""

import torch
import numpy as np
from PIL import Image, ImageDraw
from equisymbol.visual_dialogue import conditional_ink as m, reading
from research.conditional_ink import objective as o, material as d


def toy(n=2):
    pics = []
    for i in range(n):
        p = Image.new("RGB", (91 + 10 * i, 45), (207, 60 + i, 3))
        ImageDraw.Draw(p).text((4, 13), str(i + 100), fill="white")
        pics.append(m.photograph(p))
    a, b, r = [torch.from_numpy(np.stack(x)) for x in zip(*pics, strict=True)]
    text = m.question(reading.spelled("这是什么？"))
    tiles = m.cue(m.answer(reading.spelled("paper")), 1)
    blank = m.cue(None, 1)
    ss = torch.from_numpy(
        np.stack([np.concatenate((text, v), 0) for v in (tiles, blank)])
    )
    return dict(
        grey=a,
        colour=b,
        paper=r,
        label=torch.tensor([[0.05, 0.27, 0.51, 0.85], [0.03, 0.3, 0.47, 0.87]]),
        strips=ss,
        groups=torch.tensor([[3, 0], [3, 1]]),
    )


def test_raw_strip_excludes_hint():
    from dataclasses import replace

    mark = reading.spelled("blue")
    from radial.stream_folio import Folio

    old = m.question(mark)
    assert old.shape == (3, 32, 128)
    assert old.min() < 238 and old.max() == 255
    assert np.array_equal(old, m.question(Folio(tuple(replace(g) for g in mark.cells))))
    assert not np.array_equal(old, m.question(Folio(tuple(reversed(mark.cells)))))


def test_clipping_and_hidden_answer():
    assert (
        d.box(dict(rectangle=[100, 0, 120, 0, 120, 43, 100, 43], size=[100, 40]))
        is None
    )
    assert np.allclose(
        d.box(dict(rectangle=[9, -3, 13, 0, 13, 50, 7, 40], size=[100, 40])),
        [0.07, 0, 0.13, 1.0],
    )
    desc, raw, _ = d.picture(dict(question="why?", target=""), np.ones(4), ({}, {}))
    assert not desc["visible"] and np.all(raw[-1] == 255)


def test_visible_sites():
    p = torch.tensor([[0, 0, 640, 640], [0, 8, 640, 16], [15, 15, 17, 17]])
    assert m.eligible(m.lattice(), p).sum(1).tolist() == [6400, 80, 4]
    assert m.enclose(np.array([0, 0, 0.501, 0.727]), [100, 50]).tolist() == [
        0,
        0,
        51,
        37,
    ]
    assert m.enclose(np.array([1, 0, 1, 0]), [100, 50]).tolist() == [99, 0, 100, 1]


def test_site_direction_long_and_short():
    tensor = torch.arange(160.0).repeat(160, 1)[None, None]
    center = m.lattice()
    span = torch.ones_like(center) * torch.tensor([8.0, 2.0])
    off = torch.linspace(-0.36, 0.36, 5)[None, None, :, None]
    horizontal = m.trace_samples(tensor, center, span, off)
    vertical = m.trace_samples(tensor, center, span.flip(2), off)
    assert (horizontal[0, :, 20, 24].diff() > 0).all() and torch.allclose(
        vertical[0, :, 20, 24], vertical[0, 0, 20, 24]
    )


def test_duplicate_target_mass_and_no_answer():
    x = torch.eye(2)
    keys = torch.ones(2, 1, 2)
    for valid in (torch.tensor([True, True]), torch.tensor([False, False])):
        p = m.Observation(torch.zeros(2, 1), x, valid)
        v = o.pair(p, keys, torch.ones(2, 1), torch.zeros(2, dtype=torch.long), 2.0)
        assert abs(v.item() - (np.log(2.0) if valid.any() else 0.0)) < 1e-6


def test_physical_fields_and_gradients():
    torch.set_num_threads(1)
    torch.manual_seed(1200457)
    data = toy()
    net = m.Model().to(memory_format=torch.channels_last)
    loss, info = o.loss(net, data, torch.arange(2))
    assert info.shape == (10,) and info.isfinite().all()
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()
    )
    net.eval()
    with torch.no_grad():
        call = [data[k] for k in ("grey", "colour", "paper", "strips")]
        page, q, y = net(*call)
        assert (
            y.present.tolist() == [True, False] and y.delta[1].abs().max().item() == 0.0
        )
        observed = net.observe(page, call[-1][:, :3], "question")
        assert torch.allclose(q.delta, observed.delta, atol=1e-4)
        call[-1][:, -1] = torch.randint_like(call[-1][:, -1], 0, 255)
        again, a, b = net(*call)
        assert torch.equal(page.blank, again.blank) and torch.equal(
            page.span, again.span
        )
        assert torch.equal(a.delta, q.delta) and not torch.equal(b.delta, y.delta)
