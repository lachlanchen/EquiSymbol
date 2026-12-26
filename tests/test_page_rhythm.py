from dataclasses import replace
import numpy as np
from PIL import Image
import pytest
from equisymbol.visual_dialogue import page_rhythm as r
from research.page_rhythm.fit import degrade, ridge


def photo():
    p = np.full((192, 512, 3), 255, dtype=np.uint8)
    for i in range(6):
        for j in range(16 - i):
            p[32 * i + 4 : 32 * i + 28, 32 * j + 3 : 32 * j + 24] = [39, 0, 90]
    return Image.fromarray(p)


def gate(v=0.0):
    return r.Model((0.0,) * 40, (1.0,) * 40, (0.0,) * 40, v)


@pytest.mark.parametrize("grey", [True, False])
def test_restore(grey):
    im = photo()
    if grey:
        im = degrade(im, 0.875)
    out, inv, receipt = gate(1).read(im)
    assert receipt["view"] == ("added" if grey else "flow")
    assert inv.recover(out).tobytes() == im.tobytes()
    assert out.height > im.height
    if grey:
        assert out.width == im.width
    out.putpixel((5, 5), (33, 33, 33))
    with pytest.raises(ValueError):
        inv.recover(out)


def test_exact_gate():
    im = photo()
    for margin in (0.0, -1.0):
        out, inv, record = gate(margin).read(im)
        assert out is im and inv is None and not record["positive"]
    with pytest.raises(ValueError):
        replace(gate(), intercept=np.nan)
    with pytest.raises(ValueError):
        replace(gate(), scale=(1.0,) * 39 + (0.0,))


def test_blank_tiny_and_orientation():
    for size in ((1, 1), (80, 3), (31, 31)):
        for col in ("white", "black"):
            x = Image.new("RGB", size, col)
            assert gate(2.0).read(x)[0] is x
    with pytest.raises(ValueError):
        r.analyse(Image.new("L", (100, 100)))
    x, _ = r.analyse(photo())
    y, _ = r.analyse(photo().transpose(Image.Transpose.TRANSPOSE))
    np.testing.assert_allclose(x[:18], y[18:36])
    np.testing.assert_allclose(x[36:], y[36:])
    assert list(r.gaps(np.array([0, 1, 0, 0, 1, 0]))) == [(2, 4)]


def test_fit():
    z = np.zeros((4, 40))
    z[1, 4] = 4
    m, _ = ridge(z, [-1, 1, -1, -1])
    assert m.score(z[1]) > 0.9 and m.score(z[0]) < -0.9
    with pytest.raises(ValueError):
        ridge(z, [1] * 4)
