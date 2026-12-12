from dataclasses import replace
import math
import numpy as np
from PIL import Image
import pytest

from research.train_stream_material import Material, features, solve, select, sha, write


def test_unmarked():
    x = Image.new("RGBA", (110, 99), (24, 75, 92, 0))
    assert np.array_equal(features(x), features(Image.new("L", (110, 99), 255)))
    x = Image.new("RGB", (120, 90), "red")
    assert not np.array_equal(features(x), features(x.convert("L")))


def test_learn(tmp_path):
    im = [Image.new("RGB", (80, 48), col) for col in ("red", "blue", "white", "lightgrey")]
    m, report = solve(np.array([features(v) for v in im]), np.array([True, True, False, False]))
    s = [m.score(v) for v in im]
    assert min(s[:2]) > max(s[2:])
    m = select(
        m,
        [
            dict(kind="paper", part="dev", score=max(s[2:])),
            dict(kind="photo", part="dev", score=100),
            dict(kind="photo", part="fit", score=-99),
        ],
    )
    assert m.minimum == math.nextafter(max(s[2:]), math.inf)
    p = tmp_path / "model.json"
    write(p, m.dump())
    assert [Material.load(p, expected=sha(p)).accepts(v) for v in im] == [True, True, False, False]
    with pytest.raises(ValueError):
        Material.load(p, expected="a" * 64)
    with pytest.raises(ValueError):
        replace(m, intercept=float("nan"))
