from dataclasses import replace
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from radial.stream_dispatch import Gate, ARMS, DIM, row, cells
from radial.stream_folio import Glyph, Folio
from research.train_stream_dispatch import learn, objective, evaluate


def sample():
    return Folio((Glyph(2, 3, b"\0\1\2\xff" * 6, text="a"), Glyph(1, 2, b"\1\2\3\xff" * 2)))


def test_annotations_are_invisible():
    src = sample()
    alt = Folio(
        tuple(
            replace(g, box=(0, 1, g.width, 1 + g.height), text="鼠", suggested="2", method="another")
            for g in src.cells
        )
    )
    assert cells(src) == cells(alt)
    w = np.random.default_rng(17).normal(size=(DIM + 1, 3)).astype("f4")
    gate = Gate(w)
    assert gate.score(src) == gate.score(alt)
    assert sum(gate.score(src).probabilities) == pytest.approx(1.0)


def test_geometry_and_transposition():
    src = sample()
    a, b = src.cells
    other = Folio((replace(a, width=3, height=2), b))
    assert row(cells(src)) != row(cells(other))
    assert row(cells(src)) != row(cells(Folio((b, a))))
    r = row(cells(src))
    assert r[-1] == (DIM, 1.0) and sum(y * y for _, y in r[:-1]) == pytest.approx(1)
    assert len(r) == len(dict(r))


def test_malformed_and_ties():
    gate = Gate(np.zeros((DIM + 1, 3), dtype="f4"))
    assert gate.score(sample()).arm == ARMS[0]
    with pytest.raises(ValueError):
        gate.score(Folio(()))
    with pytest.raises(ValueError):
        Gate(np.full((DIM + 1, 3), np.nan, dtype="f4"))


def test_minimum():
    x = csr_matrix(np.column_stack((np.eye(3), np.ones(3))))
    y = np.array([2, 1, 0])
    w = np.arange(12) / 10
    _, g = objective(w, x, y)
    for i, b in enumerate(np.eye(12) * 1e-5):
        assert g[i] == pytest.approx(
            (objective(w + b, x, y)[0] - objective(w - b, x, y)[0]) / 2e-5, abs=1e-8
        )
    fit, report = learn(x, y)
    assert report["iterations"] <= 80
    assert evaluate(x, y, fit, 0)["correct"] == 3
