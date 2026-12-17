"""Field retrieval tests using synthetic rectangles, anonymous image prompts and native outputs."""

from itertools import product

import numpy as np
from PIL import Image, ImageDraw
import torch

from equisymbol import form_queries as q, form_reader as r, form_vision as v, form_ink as ink
from research.form_queries import links, camera, spelling, train
from radial.stream_folio import Folio


def test_square():
    for w, h in [(1234, 2760), (112, 215), (2250, 1320)]:
        s = v.Square.for_size(w, h)
        rect = np.array([[0, 0, w, h], [4, 9, w - 20, h - 40]])
        assert np.array_equal(s.to_page(s.to_square(rect)), rect)
        im = Image.new("RGB", (w, h), "white")
        assert np.all(s.plane(im) == 0)
        assert v.patches(v.single_channel(im), rect).shape == (2, 24, 128)


def test_overlap():
    p = torch.tensor([[0.0, 2.0, 10.0, 8.0], [20, 50, 23, 55], [10, 4, 14, 6]])
    for a, b in product(p, p):
        assert torch.isclose(links.iou(a, b), torch.tensor(ink.iou(a.tolist(), b.tolist())))
        assert camera.giou(a, b) <= links.iou(a, b) + 1e-6
    # Same cell, separate entities. The anchored entity wins regardless of size.
    r = torch.tensor([[[2.0, 2.0, 10.0, 10.0], [0.0, 0.0, 12.0, 12.0], [8.0, 10.0, 8.0, 10.0]]])
    role = torch.tensor([[0, 1, -1]])
    for j in (0, 1):
        i, keep = camera.ownership(r, role, torch.tensor([j]))
        assert keep.tolist() == [[j == 0, j == 1, False]]
        assert camera.vicinity(i, (r[..., 2:] - r[..., :2]) / 4, keep).eq(1).sum() == 1


def test_contrast_counts_matching_names():
    s = torch.tensor([[2.0, 2.0, -1.0], [2.0, 2.0, -1.0], [-1.0, -1.0, 1.0]])
    x = torch.tensor([4, 4, 5])
    positive = x[:, None] == x
    expected = -torch.log((s.softmax(1) * positive).sum(-1)).mean()
    torch.testing.assert_close(spelling.both(s, positive), expected)


def test_finite_objective_on_absent_destinations():
    torch.manual_seed(7)
    rows, addr, keys = 6, 8, 5
    role = torch.tensor([[0, 1, 0, 1, -1]]).expand(rows, -1)
    a = torch.arange(addr).float() * 35
    boxes = torch.stack([a, a, a + 25, a + 10], -1)[None].expand(rows, -1, -1)
    scores = torch.rand(rows, addr)
    context = torch.randn(rows, addr, q.SIZE)
    table = dict(
        score=scores,
        visual=context,
        positions=boxes,
        roles=torch.randn(rows, addr, 4),
        encodings=torch.rand(keys, 2, q.SIZE),
        temperature=torch.tensor(1.0),
    )
    pairs = torch.tensor([[[0, 1, 4], [2, 3, 1], [-1, -1, -1]]]).expand(rows, -1, -1)
    gold = boxes[:, :5].clone()
    gold[:, 1] += 800
    ok, vv, labels = links.align(boxes, scores, gold, role, pairs)
    assert ok[0].sum() == 2 and vv[0].sum() == 1 and labels[0].sum() == 3
    lesson = links.Batches(table, dict(roles=role, boxes=gold, pairs=pairs))
    net = q.Links()
    v, parts = lesson.objective(net)
    assert torch.isfinite(parts).all()
    v.backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in net.parameters())


def test_pictured_call_round_trip():
    torch.manual_seed(21)
    image = Image.new("RGB", (288, 368), "white")
    draw = ImageDraw.Draw(image)
    for y in range(4, 360, 30):
        draw.text((4, y), "Example", fill="black")
        draw.rectangle((76, y, 146, y + 18), fill=(121, 17, y // 2))
    reader = r.Reader(q.Reader())
    book = reader.open(image)
    printed = ink.print_name("Example")
    typed, actual, blank = book.ask_many(["Example", printed, None])
    assert typed.as_dict() == actual.as_dict()
    for a in (typed, blank):
        assert a.address is not None and len(a.paths) == q.K
        assert abs(sum(a.paths) - a.mass) < 1e-6
        assert a.original == ink.quote(image, a.position)
        assert a.original.cells[0].rgba == Folio.read(a.original.framed()).cells[0].rgba
    again = book.ask(actual.original)
    assert len(again.original) == 1


def test_frozen_rates():
    for cfg in (camera, spelling, links):
        assert abs(train.rate(cfg, cfg.STEPS) - 0.05 * cfg.RATE) < 1e-10
