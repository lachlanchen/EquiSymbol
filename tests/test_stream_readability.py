from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image
import torch
from radial.glyph_sign import H, PRINT
from radial.stream_readability import descriptors, translated, Selective, unlabelled
from radial.stream_folio import Folio
from research.fit_stream_readability import fit, choose, apply, groups
from research.score_stream_readability import interval, matched_rank, decision


def test_border():
    x = torch.zeros(1, 1, H, H)
    x[0, 0, 0, 0] = 1
    z = translated(x)
    assert z.sum() == 3
    assert z[0, 0, 0, 0, 0] == 1
    assert z[0, 2, 0, 0, 1] == 1
    assert z[0, 4, 0, 1, 0] == 1


def test_affinity_does_not_reduce_to_a_probability():
    raw = torch.zeros((1, 5, 9))
    era = torch.ones((1, 5, PRINT + 2))
    raw[:, :, 2] = 7
    f = descriptors(raw, era)
    g = descriptors(raw + 5, era)
    assert f.matrix.shape == (1, 48)
    np.testing.assert_array_equal(f.joint, g.joint)
    assert f.matrix[0, 0] == 7 and g.matrix[0, 0] == 12
    raw[0, 2, 1] = 15
    h = descriptors(raw, era)
    assert h.candidates[0] == 2 and np.allclose(h.matrix[0, 40], 0.8)
    raw[0, 3, 0] = float("nan")
    with pytest.raises(ValueError):
        descriptors(raw, era)


def test_no_alphabet_identity_feature():
    torch.manual_seed(34128)
    z = torch.randn(10, 5, 25)
    c = torch.randn(10, 5, PRINT + 2)
    p = torch.randperm(z.shape[-1])
    f, g = descriptors(z, c), descriptors(z[:, :, p], c)
    np.testing.assert_allclose(f.matrix, g.matrix, rtol=1e-5, atol=2e-6)
    np.testing.assert_array_equal(f.candidates, p[g.candidates].numpy())


def test_tie_preserving_threshold_against_exhaustive():
    rng = np.random.default_rng(42)
    for _ in range(250):
        p = rng.integers(0, 17, 180) / 16
        eligible = rng.random(len(p)) > 0.18
        correct = rng.random(len(p)) > 1 - p
        unknown = ~correct & (rng.random(len(p)) > 0.4)
        valid = []
        for threshold in sorted(set(p[eligible])):
            mask = (p >= threshold) & eligible
            if correct[mask].mean() >= 0.95 and unknown[mask].sum() <= 0.10 * unknown.sum():
                valid.append(threshold)
        cut = choose(p, eligible, correct, unknown)
        assert cut == min(valid, default=None)
        keep = apply(p, eligible, cut)
        assert not (keep & ~eligible).any()
        if cut is None:
            assert not keep.any()
    assert groups(["水", "水", "a"]).tolist()[0] == groups(["a", "水"]).tolist()[1]


def test_identical_coverage_and_grouped_bootstrap():
    keep = matched_rank(np.array([1.0, 0.9, 0.9, 0.9, 0.8]), np.ones(5, dtype=bool), 2)
    assert keep.tolist() == [True, True, False, False, False]
    assert interval(["A", "A", "B", "B"], np.array([1, -1, 1, -1]))["bounds"] == [0, 0]
    old = np.ones(100, dtype=bool)
    right = old.copy()
    right[-10:] = False
    confidence = right.astype(float)
    valid = dict(learned=right, probability=right)
    info = decision(
        np.arange(100), old, valid, old, confidence, confidence, right, ~right, np.array(["A"] * 100)
    )
    assert info["choice"] == "probability"
    old[3] = False
    with pytest.raises(ValueError, match="ceiling"):
        decision(
            np.arange(100), old, valid, old, confidence, confidence, right, ~right, np.array(["A"] * 100)
        )


def test_unknown_pixels_do_not_turn_into_text():
    raw = np.arange(36 * 29 * 4, dtype=np.uint8).reshape(36, 29, 4)
    im = Image.fromarray(raw)
    f = unlabelled(im)
    assert f.project(suggestions=True) == "\ufffc"
    assert f.cells[0].text is None and f.cells[0].suggested is None
    assert Folio.read(f.framed(1)).cells[0].rgba == raw.tobytes()
    spec = dict(coefficient=[0.0] * 48, intercept=0.0, cuts={"probability": 0.8})
    select = Selective(spec, mode="probability")
    assert select.review(None, im, SimpleNamespace(score=0.8))[1] is None
    assert select.review(None, im, SimpleNamespace(score=0.79))[1] == f


def test_calibrator_uses_only_the_selected_covariates():
    rng = np.random.default_rng(12)
    data = rng.normal(size=(300, 48))
    data[:, 29] = 1
    positive = data[:, 22] > 0
    spec, diag = fit(data, positive)
    values = Selective(spec).scores(SimpleNamespace(matrix=data))
    assert np.mean((values > 0.5) == positive) > 0.98
    assert diag["parameters"] == 49
    assert np.isfinite(values).all()
