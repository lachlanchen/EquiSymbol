import copy
import pytest
import torch
from PIL import Image, ImageDraw
from radial.stream_brush import Reader, Brush
from radial.stream_brush_field import DeferredReader


def example():
    torch.manual_seed(1403)
    model = Brush(67, width=32).requires_grad_(False).eval()
    alphabet = [chr(0x4E00 + i) for i in range(67)]
    return Reader(copy.deepcopy(model), alphabet, 0.6), DeferredReader(model, alphabet, 0.6)


def test_projection():
    old, current = example()
    assert not hasattr(current.grid, "projected")
    assert current.grid.table is current.model.names
    z = torch.randn(7, 32)
    z[0] = 0
    s, f = old.grid.scores(z)
    t, g = current.grid.scores(z)
    torch.testing.assert_close(t, s, rtol=0, atol=1e-12)
    torch.testing.assert_close(f, g, rtol=0, atol=1e-12)
    for j in (0, 13, 66):
        assert torch.equal(current.grid.code(j), old.grid.code(j))
        values, _ = current.grid.scores(z, lambda x: x + 96 * current.grid.code(j))
        assert (values.argmax(1) == j).all()
    with pytest.raises(ValueError):
        current.grid.code(True)
    with pytest.raises(ValueError):
        current.grid.scores(z, lambda x: x.float())
    with pytest.raises(ValueError):
        current.grid.scores(z, lambda x: x * float("nan"))


def test_observation():
    old, current = example()
    im = Image.new("RGBA", (50, 48), "white")
    ImageDraw.Draw(im).line((11, 2, 11, 38, 36, 35), fill="black", width=7)
    x, y = (r.read(im, field=True) for r in (old, current))
    assert x.guesses == y.guesses and x.text == y.text
    assert im.tobytes() == y.glyph.rgba and len(y.ink) == 1
    assert (
        current.read(im, edit=lambda v: v + 96 * current.grid.code(6)).guesses[0] == current.letters[6]
    )
    assert current.read(Image.new("L", (10, 10), 255)).decision == "blank"
    with pytest.raises(ValueError):
        DeferredReader(Brush(3, 32), list("abc"), 0.6)
