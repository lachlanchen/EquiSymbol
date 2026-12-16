from numpy.testing import assert_allclose
import numpy as np
import pytest
from PIL import Image
from radial.stream_folio import Folio, Glyph
from research.glyph_law.consult.fit import balance, fit, linear, objective, extract
from equisymbol.decide import load_reader, Gate


def test_balance_has_exact_role_prior():
    for y in ([0, 0, 1], [1, 1, 0, 1, 1, 1, 1]):
        p = balance(y)
        for k in (0, 1):
            assert np.isclose(sum(v for i, v in zip(y, p, strict=True) if i == k), 0.5)
    with pytest.raises(ValueError):
        balance([1, 2, 0])


def test_gradient_and_bias_on_imbalanced_data():
    X = np.array([[1, 1, 9], [0.0, 1, -2], [2, 3, 4], [7, 0.1, 2]])
    y = np.array([0, 0, 1, 0])

    def val(b):
        return objective(b, X, y, balance(y))

    w = np.array([0.03, -0.9, 0.7, 0.1])
    loss, g = val(w)
    numerical = np.array([(val(w + v)[0] - val(w - v)[0]) / 2e-6 for v in 1e-6 * np.eye(4)])
    assert_allclose(numerical, g, rtol=1e-6, atol=1e-7)
    assert np.isfinite(loss)
    assert np.isfinite(val(w * 10000.0)[0])
    blank, stats = fit(np.ones_like(X), y)
    assert_allclose(blank, 0, atol=1e-7)
    assert stats["max_gradient"] < 1e-7


def test_raw_affine_unchanged_by_feature_scales():
    rng = np.random.default_rng(76)
    x = rng.normal(size=(100, 12))
    y = (x[:, 1] * 3 + x[:, 4] > 0).astype(int)
    a, info = fit(x, y)
    z = x * rng.uniform(0.5, 10, size=12) + 0.8
    b, _ = fit(z, y)
    assert info["parameters"] == 13
    assert_allclose(linear(x, a), linear(z, b), atol=1e-6)
    assert ((linear(x, a) > 0) == y).mean() > 0.9


def test_frozen_feature_batch_and_real_gate():
    pages = [
        Folio(
            tuple(Glyph.from_image(Image.new("L", (16, 13), ((i * j) % 256))) for j in range(1, i + 3))
        )
        for i in range(1, 43)
    ]
    reader = load_reader()
    f, note = extract(reader, pages)
    assert note["reversals"] == 42 and note["bag_error"] < 1e-9
    assert np.array_equal(f["length"][:, 0], np.arange(3, 45))
    y = (f["length"][:, 0] > 21).astype(int)
    for k, v in f.items():
        w, stats = fit(v, y)
        assert np.isfinite(stats["loss"]) and stats["parameters"] == v.shape[1] + 1
        if k == "context":
            gate = Gate(reader, w)
            assert_allclose([gate.decide(page).score for page in pages], linear(v, w), atol=5e-4)
