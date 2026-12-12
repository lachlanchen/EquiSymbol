import numpy as np
from PIL import Image
import torch
import pytest

from radial.stream_folio import Folio, Glyph
from radial.stream_tracing import Brush, Tracer, patch, visual, read_pixels
from research.stream_bone_pairs import Pair, intersect, exchange, split_fit
from research.train_stream_tracing import jitter, choose, objective, dice, conventional, macro


def test_no_textual_condition():
    torch.manual_seed(553)
    cells = np.random.default_rng(6622).integers(0, 256, size=(3, 64, 64), dtype=np.uint8)
    clean = read_pixels(cells)
    tagged = Folio(
        tuple(
            Glyph(x.width, x.height, x.rgba, text=c, suggested=c, method="altered")
            for x, c in zip(clean.cells, "字形口")
        )
    )
    tracer = Tracer(Brush(), 0.45)
    out = tracer(clean)
    y = tracer(tagged)
    assert np.array_equal(out.logits, y.logits)
    assert out.output == y.output and y.output.project() == "\ufffc" * 3
    assert all(np.array_equal(patch(g), z) for g, z in zip(clean.cells, cells))
    assert Folio.read(y.output.framed()) == y.output.strip_labels()
    assert not len(tracer(Folio(())).output)
    with pytest.raises(ValueError):
        tracer.predict(clean, 0)


def test_open_shape_and_alpha():
    cell = Glyph.from_image(Image.new("RGBA", (100, 8), (0, 0, 0, 0)))
    assert patch(cell).shape == (64, 64) and patch(cell).min() == 255
    words = np.zeros((3, 64, 64), bool)
    words[1, 1:23, 11] = True
    r = visual(words)
    assert r.cells[0].digest != r.cells[1].digest and r.cells[0].digest == r.cells[2].digest


def test_fit_gradient_and_threshold_controls():
    torch.manual_seed(0)
    x = torch.rand(4, 64, 64) * 255
    y = x > 119
    z, m = jitter(x, y, torch.Generator().manual_seed(19))
    net = Brush()
    loss = objective(*net(z), m)
    loss.backward()
    assert all(q.grad is not None and q.grad.isfinite().all() for q in net.parameters())
    pairs = [np.arange(3), np.array([3])]
    stages, best = conventional(x.numpy().astype("u1"), y.numpy(), pairs)
    assert len(stages) == 38 and best["dice"] > 0.93
    assert macro(np.array([0.0, 0.0, 0.0, 1.0]), pairs) == 0.5
    assert choose([dict(dice=0.527), dict(dice=0.5301), dict(dice=0.531)]) == 1
    assert np.all(dice(y.numpy(), y.numpy()) == 1.0)


def test_split_masks_and_donor():
    a = Pair("a", 0, 0, 0, "x", "u")
    b = Pair("b", 0, 0, 1, "y", "v")
    c = Pair("c", 0, 0, 2, "z", "u")
    d = Pair("d", 0, 0, 3, "w", "t")
    rows, stats = split_fit(dict(train=[a], dev=[b], heji=[c], huadong=[d]))
    assert rows["train"] == [] and stats == {"facsimile": 1}
    assert intersect(rows)["dev-heji"] == dict(rubbing=0, facsimile=0, piece=0)
    assert exchange([a, a, b, c, c, c]).tolist() == [2, 2, 3, 0, 1, 0]
