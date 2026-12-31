"""Geometry, fit, separation and review rules without using a real receipt."""

from dataclasses import replace
from hashlib import sha256
import json
from math import log, log1p
import numpy as np
import pytest

from equisymbol import ink_confidence as ic, scan_vision, scan_plane
from . import fit, reserve


def fixture():
    words = scan_vision.Words(
        np.array([[1, 2, 35, 12], [38, 2, 60, 12], [1, 14, 35, 24]], np.int32),
        np.array([0, 0, 1], np.int32),
        np.array([0.5, 1.0, 0.25]),
        np.array([[0, 3, 5, 3], [0, 6, 8, 1], [2, 2, 4, 89]], np.int32),
        np.array([0.25, 1.0, 0.75]),
    )
    p = scan_plane.document(words, (26, 64))
    assert p.word.tolist() == [0, 0, -1, 1, -1, 2]
    return words, p


def pick(p, left=0, h=6, prob=0.6):
    return dict(
        start=left,
        end=h,
        word=p.word[left:h].tolist(),
        unknown=np.flatnonzero(p.keys[left:h] == 96).tolist(),
        status="ok",
        camera="scan",
        stop="interval",
        probability=prob,
    )


def test_optical_alignment():
    w, p = fixture()
    s = ic.Signals.open(p, w)
    v = ic.measure(pick(p), s)
    np.testing.assert_allclose(
        v,
        [
            0.6,
            log(0.6),
            log(0.4),
            log(6),
            log(6),
            log1p(3),
            1,
            0,
            0,
            0,
            0.5,
            log1p(-log(0.25 * 0.75 * 1e-6)),
            0.25,
            1.75 / 3,
            log1p(-log(0.5 * 0.25)),
            0.25,
            0.5,
            1.75 / 3,
        ],
    )
    v = ic.measure(pick(p, 1, 3, 1.0), s)
    assert v[6:12] == (0, 1, 1, 1, 1, 0)
    assert v[12:15] == pytest.approx([0.5, 0.5, log1p(-log(0.5))])
    v = ic.measure(pick(p, 2, 3, 0.0), s)
    assert v[8:16] == (1, 0, 0, 0, 0, 0, 0, 0)
    assert np.isfinite(v).all()
    assert ic.measure(pick(p, 3, 4), s)[9:16] == pytest.approx(
        (0, 0, log1p(-log(1e-6)), 1, 1, 0, 1)
    )


def test_fail_closed():
    w, p = fixture()
    s = ic.Signals.open(p, w)
    assert ic.measure(dict(camera="lines"), None) is None
    assert ic.measure(dict(camera="scan", status="overflow"), None) is None
    for changes in (
        {"probability": float("nan")},
        {"start": 3},
        {"unknown": []},
        {"end": 19},
        {"stop": "cap"},
    ):
        with pytest.raises(ValueError):
            ic.measure({**pick(p), **changes}, s)
    with pytest.raises(ValueError):
        ic.Signals.open(replace(p, keys=p.keys[::-1]), w)
    with pytest.raises(ValueError):
        ic.measure(pick(p), None)


def test_leave_whole_documents_out():
    def page(d, i):
        return dict(document=d, page=i, encoded=str(i), pixels=str(i + 1))

    orig = [page("a", 1), page("a", 2), page("b", 3), page("c", 4), page("d", 5)]
    qs = {i: [dict(id=10 + i)] for i in range(1, 6)}
    val = [dict(**page("e", 1), id=13), dict(**page("d", 100), id=400)]
    bad, why = reserve.exclude(orig, qs, val)
    assert bad == {"a", "b", "d"}
    assert why == {"document": 1, "encoded": 1, "pixels": 1, "page": 1, "id": 1}


def test_fit_gradient_and_identity():
    g = np.random.default_rng(47)
    x = np.c_[np.ones(40), g.normal(size=(40, 6))]
    w = g.normal(size=7)
    y = np.arange(40) % 2
    eps = 1e-5
    lines = np.eye(7) * eps
    for f, analytic in ((fit.objective, fit.grad), (fit.grad, fit.hessian)):
        numerical = np.asarray(
            [(f(w + d, x, y) - f(w - d, x, y)) / (2 * eps) for d in lines]
        )
        np.testing.assert_allclose(numerical, analytic(w, x, y), rtol=1e-6, atol=1e-8)
    # A slope includes a penalty. A shift to the base rate does not.
    assert fit.objective(w, np.zeros_like(x), y) == pytest.approx(
        40 * log(2) + 0.5 * w[1:] @ w[1:]
    )


def test_ink_only_signal_and_integrity(tmp_path):
    w, p = fixture()
    a = ic.measure(pick(p), ic.Signals.open(p, w))
    b = ic.measure(pick(p), ic.Signals.open(p, replace(w, probabilities=np.zeros(3))))
    x = np.asarray([a, b] * 25)
    y = np.asarray([1.0, 0.0] * 25)
    table = {}
    for k, width in ic.ARMS.items():
        row, info = fit.fit(x, y, width)
        assert info["hessian_minimum"] > 0
        assert row["scale"][0] == 1.0
        table[k] = row
    obj = dict(format="ink-confidence/1", cut=0.8, reader="model", models=table)
    path = tmp_path / "confidence.json"
    path.write_text(json.dumps(obj))
    digest = sha256(path.read_bytes()).hexdigest()
    models = ic.restore(path, digest, "model")
    assert models["site"](a) == pytest.approx(0.5)
    assert models["site"](a) == models["site"](b)
    assert models["ink"](a) > 0.8 and models["ink"](b) < 0.2
    assert ic.assess(models, dict(camera="lines"), None) == dict(mass=0, site=0, ink=0)
    with pytest.raises(ValueError):
        ic.restore(path, digest, "other")
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        ic.restore(path, digest, "model")
