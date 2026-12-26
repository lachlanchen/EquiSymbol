from hashlib import sha256
import numpy as np
from PIL import Image, ImageDraw
import pytest

from equisymbol.visual_dialogue import ordered_axes as a


def sample(size=(515, 211)):
    x = Image.new("RGB", size, (255, 255, 255))
    d = ImageDraw.Draw(x)
    for y in range(0, size[1], 32):
        for u in range(0, size[0] // 2 + y % 127, 28):
            d.rectangle((u + 4, y + 6, u + 23, y + 26), fill="#271433")
    return x


def net():
    rng = np.random.default_rng(104)
    v = (a.SIZE,)
    weights = tuple(
        x
        for i, j in zip(a.SIZES, a.SIZES[1:])
        for x in (rng.normal(size=(j, i)) * 0.03, rng.normal(size=(j,)) * 0.01)
    )
    return a.Model(np.zeros(v), np.ones(v), weights)


@pytest.mark.parametrize("size", [(13, 1), (1, 1), (33, 255), (511, 198), (498, 747)])
def test_axes(size):
    model = net()
    rng = np.random.default_rng(912)
    for x in (
        sample(size),
        Image.fromarray(rng.integers(0, 256, (*size, 3), dtype=np.uint8)),
    ):
        x2 = x.transpose(Image.Transpose.TRANSPOSE)
        u, _ = a.features(x)
        v, _ = a.features(x2)
        assert np.array_equal(v, u[::-1])
        score = model.predict(u)
        flipped = model.predict(v)
        assert score == (flipped[0], -flipped[1])
        y, back, info = model.read(x)
        assert not (info["positive"] and model.read(x2)[2]["positive"])
        assert (back.recover(y) if back else y).tobytes() == x.tobytes()


def test_controller():
    x = Image.new("RGB", (128, 128), "white")
    m = net()
    assert m.read(x)[2]["direction"] == 0.0
    assert not m.read(x)[2]["positive"]
    with pytest.raises(ValueError):
        m.read(x.convert("L"))
    with pytest.raises(ValueError):
        m.predict(np.zeros((a.SIZE, 2)))
    with pytest.raises(ValueError):
        a.decision(np.full((2, 2), np.inf))
    assert a.decision([[1, 0], [1, 0]]) == (1, 0)


def test_projection():
    rng = np.random.default_rng(7)
    for z in rng.normal(size=(256, 2, 2)):
        x, y = a.decision(z)
        p, q = z
        target = np.array([[1, 1], [1, -1]])
        raw = ((z - target) ** 2).sum()
        loss = 2 * ((x - 1) ** 2 + (y - 1) ** 2)
        difference = 0.5 * ((p[0] - q[0]) ** 2 + (p[1] + q[1]) ** 2)
        assert raw == pytest.approx(loss + difference)
        assert loss >= 2 or min(x, y) > 0


def test_install(tmp_path):
    m = net()
    f = tmp_path / "a.npz"
    np.savez(
        f,
        centre=m.centre,
        scale=m.scale,
        **{"v" + str(i): p for i, p in enumerate(m.layers)},
    )
    v = a.Model.load(f, sha256(f.read_bytes()).hexdigest())
    assert v.read(sample())[2] == m.read(sample())[2]
    with pytest.raises(ValueError):
        a.Model.load(f, "0" * 64)
