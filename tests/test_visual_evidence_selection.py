import hashlib
import numpy as np
from PIL import Image, ImageDraw
import pytest
from safetensors.torch import save
import torch

from equisymbol.visual_dialogue import glance as g
from equisymbol.visual_dialogue import volume
from radial.stream_folio import Glyph


def paper():
    rows = []
    for i, name in enumerate(("Heading", "Reading", "Time")):
        mark = Image.new("RGB", (110, 42 * (i + 1)), ("red", "green", "blue")[i])
        rows.append(volume.Slot(name, name, Glyph.from_image(mark), ({"field": name},)))
    return volume.Table("Cobb", tuple(rows)).render()


def test_rules():
    page, boxes = paper()
    rows = g.detect(page)
    assert len(rows.bands) == len(boxes)
    for band, (_, y, _, y1) in zip(rows.bands, boxes, strict=True):
        assert band[0] < y < y1 < band[1]
    assert np.array_equal(rows.keep(page, range(3)), page)
    assert rows.labels(page).shape == (3, 32, 192)
    occluded = page.copy()
    for b in boxes:
        ImageDraw.Draw(occluded).rectangle(b, fill="white")
    assert np.array_equal(rows.labels(occluded), rows.labels(page))


def test_move():
    page, boxes = paper()
    rules = g.detect(page)
    selected = g.select(page, rules, [0.2, -1, 0.3])
    assert selected.indices == (0, 2)
    alt = g.select(page, rules, [0.2, -1, 0.3], displace=1)
    assert alt.indices == (0, 1)
    top = rules.top
    for box in selected.boxes:
        y = box[1]
        end = top + box[3] - y
        assert (
            selected.view.crop((0, top, page.width, end)).tobytes()
            == page.crop(box).tobytes()
        )
        top = end
    assert g.select(page, rules, [-1, 0, -1]).view.tobytes() == page.tobytes()
    with pytest.raises(ValueError):
        g.select(page, rules, [1, float("nan"), 0])
    with pytest.raises(ValueError):
        rules.keep(page, [0, 2, 2])


def test_full_if_unsupported(tmp_path):
    im = Image.new("RGB", (300, 160), "white")
    raw = save(g.Glance().state_dict())
    path = tmp_path / "test"
    path.write_bytes(raw)
    net = g.Reader.load(path, hashlib.sha256(raw).hexdigest())
    with pytest.raises(ValueError):
        g.Reader.load(path, "no")
    assert net.look(im, im).view is im
    page, _ = paper()
    assert len(net.look(im, page).scores) == 3
    assert net.look(page, page).view is page


def test_order_is_not_a_feature():
    x = torch.rand((2, 1, 96, 224))
    labels = torch.rand((7, 1, 32, 192))
    indices = torch.randperm(7)
    n = g.Glance().eval()
    pred = n(x, labels)
    assert torch.allclose(pred[:, indices], n(x, labels[indices]), atol=1e-5)
    pred.square().mean().backward()
    for component in (n.words, n.predict, n.title):
        assert all(torch.isfinite(p.grad).all() for p in component.parameters())
        assert sum(p.grad.abs().sum() for p in component.parameters()) > 0
