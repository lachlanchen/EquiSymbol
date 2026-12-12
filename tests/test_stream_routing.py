from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image

from radial.stream_folio import Folio
from radial.stream_plate import Item
from radial.stream_routing import BookReader, WIDTH, PageGate, preview, orient, views
from research.train_stream_routing import key, objective, rate


def test_four_views_and_fresh_bytes():
    im = Image.fromarray(np.random.default_rng(123).integers(0, 256, (192, 192, 4), dtype="u1"))
    net = PageGate(np.zeros(WIDTH), 0.9)
    first = views(*preview(im))
    for j in range(4):
        img = orient(im, j)
        assert np.array_equal(views(*preview(img)), np.roll(first, -j, axis=0))
        assert orient(img, (-j) % 4).tobytes() == im.tobytes()
        assert not net(img).accepted
    assert not preview(Image.new("L", (17, 18), 128))[0].any()


def test_two_required_and_no_hidden_ocr():
    im = Image.new("RGBA", (21, 28), (2, 40, 200, 70))
    reject = PageGate(np.zeros(WIDTH), 0.9)
    accept = PageGate(np.zeros(WIDTH), 0.4)
    assert BookReader(reject, None)(im) is None
    pair = [Item(0.99, "column", (1, j, 11, 10 + j)) for j in [2, 15]]
    assert BookReader(accept, SimpleNamespace(read=lambda im: pair[:1]))(im) is None
    p = BookReader(accept, SimpleNamespace(read=lambda im: pair))(im)
    assert len(p.cells) == 2 and p.active
    assert p.cells.fingerprint == Folio.read(p.cells.framed()).fingerprint
    assert all(c.text is None for c in p.cells.cells)


def test_exact_selection_and_binary_gradient():
    values = np.array([[0.89, 0.01, 0.02, 0.01], [0.85, 0.87, 0.01, 0.01], [0.86, 0.04, 0.05, 0.01]])
    labels = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
    grid = [rate(values, labels, 0.1, a) for a in (0.5, 0.86, 0.87, 0.88, 0.90)]
    assert not grid[0]["qualifies"] and grid[0]["rotated"] == 1 and grid[0]["false"] == 1
    assert max([d for d in grid if d["qualifies"]], key=key)["threshold"] == 0.88
    r = np.random.default_rng(111)
    x = r.normal(size=(12, 19))
    y = labels.ravel()
    w = r.normal(size=19)
    u = r.normal(size=19)
    loss, grad = objective(w, x, y, 0.03)
    d = objective(w + u * 1e-6, x, y, 0.03)[0] - objective(w - u * 1e-6, x, y, 0.03)[0]
    assert np.isfinite(loss) and abs(d / 2e-6 - u @ grad) < 1e-7
    with pytest.raises(ValueError):
        PageGate(np.zeros(WIDTH - 1), 0.5)
