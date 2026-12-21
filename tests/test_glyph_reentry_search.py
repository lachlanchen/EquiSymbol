import numpy as np
from PIL import Image
import pytest
import torch
from equisymbol.visual_dialogue import search_ink as s


def test_peak_inside():
    x = torch.zeros((16, 16, 5))
    x[..., 0] = -60
    x[4, 4, 0] = 3
    x[4, 5, 0] = 4
    x[13, 1, 0] = 8
    a = s.peaks(x, (0, 8, 64, 40)).numpy()
    assert a[0, 0] == pytest.approx(1 / (1 + np.exp(-4)))
    assert a[1, 0] < 0.001
    np.testing.assert_allclose(
        (a[0, 1:3] + a[0, 3:]) * 0.5, [22 / 64, 10 / 40], rtol=1.0e-6
    )


def test_suppress():
    a = np.array(
        [
            [0.95, 0.1, 0.1, 0.4, 0.6],
            [0.9, 0.11, 0.12, 0.4, 0.6],
            [0.8, -0.1, 0.6, 0.2, 1.1],
        ]
    )
    b = np.array([[0.95, 0.6, 0.1, 0.9, 0.4], [0.75, 0.3, 0.5, 0.301, 0.6]])
    boxes, confidence = s.bank([a, b], (100, 100))
    assert boxes.tolist() == [[10, 10, 40, 60], [60, 10, 90, 40], [0, 60, 20, 100]]
    np.testing.assert_array_equal(confidence, [0.95, 0.95, 0.8])
    b, c = s.bank([-a], (80, 90))
    assert b.tolist() == [[0, 0, 80, 90]] and not c.any()


def test_evidence():
    boxes = np.array([[0, 0, 10, 20], [15, 0, 25, 20]])
    cues = np.eye(2, dtype="float32")
    site = s.Photograph((30, 20), boxes, np.array([0.7, 0.8]), cues)
    mass = np.array([1.0])
    field = (mass, np.array([[0.5, 0, 25 / 30, 1]]))
    z = site.choice(cues[0], field, cues[1])
    assert {k: int(a.argmax()) for k, a in z.items()} == dict(
        image=1, reply=0, map=1, combined=0, transferred=1
    )
    assert site.locate(cues[0], field) == ([0, 0, 10, 20], 0)
    assert site.locate(None, field) == ([15, 0, 25, 20], 1)
    assert site.locate(cues[0]) == ([0, 0, 10, 20], 0)
    check = site.choice(None, field)
    np.testing.assert_equal(check["combined"], check["map"])
    np.testing.assert_equal(check["reply"], check["image"])
    with pytest.raises(ValueError):
        site.choice(cues[0], (mass * 0, field[1]))


def test_pixel_path(monkeypatch):
    torch.manual_seed(100)
    torch.set_num_threads(1)
    monkeypatch.setattr(s, "SCALES", (256,))
    search = s.Search(s.net.Detector().eval(), s.net.Matcher().eval(), "cpu")
    page = Image.new("RGB", (160, 100), "white")
    site = search.inspect(page)
    assert 1 <= len(site.confidence) <= 96
    assert site.codes.shape == (len(site.boxes), s.net.DIM)
    assert search.query(None) is None
    assert site.size == page.size
    box, ix = site.locate(site.codes[0])
    assert box == site.boxes[ix].tolist()
    assert page.crop(box).width > 0
