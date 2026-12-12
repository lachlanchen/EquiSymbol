import numpy as np
import pytest
from PIL import Image
import torch

from radial.stream_inline import Heat, Paragraph, Mark, iou, adjust, extract
from research.stream_inline_material import components, qualifies


def test_connected_picture_reuse():
    def letter(c, d):
        return dict(file=c, raster=d)

    rows = [
        dict(drawings=[letter("a", "x")]),
        dict(drawings=[letter("c", "z")]),
        dict(drawings=[letter("a1", "x"), letter("b", "w")]),
        dict(drawings=[letter("b", "w")]),
    ]
    components(rows)
    assert rows[0]["group"] == rows[2]["group"] == rows[3]["group"] != rows[1]["group"]
    assert qualifies(47, 88) and not qualifies(12, 48) and not qualifies(89, 89) and not qualifies(3, 1)


def test_projection_and_exact_color():
    a = np.random.default_rng(117).integers(0, 256, size=(96, 128, 4), dtype="u1")
    im = Image.fromarray(a)
    boxes = [(3, 10, 40, 46), (44, 8, 69, 40), (8, 54, 30, 75)]
    folio = extract(im, [Mark(b, 0.65) for b in reversed(boxes)])
    assert [g.box for g in folio.cells] == boxes and [g.line for g in folio.cells] == [0, 0, 1]
    assert folio.project() == "\ufffc" * 3
    for g in folio.cells:
        assert g.rgba == im.crop(g.box).tobytes() and g.text is None
    assert len(extract(im, [])) == 0
    with pytest.raises(ValueError):
        extract(im, [Mark((40, 35, 129, 84), 0.7)])


def test_cut_at_valley():
    mask = np.zeros((42, 85), bool)
    mask[9:37, 16:42] = True
    mask[9:37, 48:79] = True
    assert adjust((15.5, 8, 41, 38.8), mask) == (16, 9, 42, 37)
    assert adjust((0, 0, 84, 42), ~np.ones_like(mask)) is None
    assert iou((0, 0, 8, 8), (0, 0, 4, 8)) == 0.5
    assert iou((0, 0, 2, 2), (2, 2, 3, 3)) == 0


def test_shape_and_blank():
    net = Heat().eval()
    assert sum(p.numel() for p in net.parameters()) <= 130000
    h, r = net(torch.zeros(2, 1, 56, 100))
    assert list(h.shape) == [2, 14, 25] and list(r.shape) == [2, 4, 14, 25]
    assert len(Paragraph(net, 1.0)(Image.new("RGB", (63, 71), "white"))) == 0
