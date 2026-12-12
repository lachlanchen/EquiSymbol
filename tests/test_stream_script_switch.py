import numpy as np
from PIL import Image
import pytest
from radial.stream_script_switch import features, Gate, Switch
from research.train_stream_script_switch import train


def test_features():
    for n in (1, 2, 33, 124):
        raw = np.zeros((n, 3), dtype="u1")
        assert len(features(raw)) < 255 and np.isfinite(features(raw)).all()
        assert np.array_equal(features(raw), features(255 - raw))
    with pytest.raises(ValueError):
        Gate([np.inf])


def test_selector():
    x = np.arange(128)[None, :]
    y = x.T
    a = Image.fromarray((((x // 3 + y // 6) % 2) * 255).astype("u1"))
    b = Image.fromarray((((x // 12 + y // 3) % 2) * 255).astype("u1"))
    values = np.stack([features(np.asarray(im)) for im in (a, b) * 12])
    model, _ = train(values, np.arange(24) % 2)
    calls = []

    class Probe:
        def __init__(self, name):
            self.name = name

        def candidates(self, img):
            calls.append((self.name, img))
            return ()

    gate = Switch(model, Probe("a"), Probe("b"))
    assert gate.read(a)[0] == "contrast" and calls == [("b", a)]
    assert gate.read(b)[0] == "regions" and calls[1:] == [("a", b)]
