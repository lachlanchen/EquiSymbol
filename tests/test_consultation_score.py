from types import SimpleNamespace
from zipfile import ZipFile
import numpy as np
import pytest

from research.consultation import score as g
from research.consultation import read as m
from research.consultation import choose as s


def test_qualification():
    rows = []
    for i in range(32):
        for j in range(2):
            scores = {}
            for k in m.MODES:
                flag = k in ("supplied", "opened") or j == 0
                scores[k] = dict(
                    correct=flag,
                    spelling=flag,
                    literal=flag,
                    complete=True,
                    cap=False,
                    missing=False,
                    decisions=1,
                    seconds=0.1,
                )
            rows.append(
                dict(
                    rank=i,
                    index=j,
                    family=str(i),
                    asked=("en", "zh")[j],
                    scores=scores,
                    status="opened",
                    right_page=True,
                    seconds=0.2,
                )
            )
    out = g.describe(rows, np.random.default_rng(s.STUDY))
    assert out["passed"] and out["pairs"]["opened-alone"]["interval"] == [1, 1]
    for r in rows:
        r["scores"]["exchanged"]["correct"] = True
    assert not g.describe(rows, np.random.default_rng(s.STUDY))["passed"]
    with pytest.raises(AssertionError):
        g.describe(rows[1:] + rows[:1], np.random.default_rng(1))


def test_spelling():
    a = SimpleNamespace(complete=True, text="three   Words")
    assert g.hit(a, "ＴHree words", True)
    assert not g.hit(a, "three words", False)
    a.complete = False
    assert not g.hit(a, "three words", True)


def test_transport(tmp_path):
    source = m.r.take("how many?")
    p = tmp_path / "bits.zip"
    seen = set()
    with ZipFile(p, "x") as z:
        files = m.stored(source.assets(), z, seen)
        assert files == m.stored(source.assets(), z, seen)
    with ZipFile(p) as z:
        assert source == m.restore(z, files)
        assert len(z.namelist()) == 1
    p = tmp_path / "bad.zip"
    with ZipFile(p, "x") as z:
        z.writestr(next(iter(seen)), b"altered")
    with ZipFile(p) as z, pytest.raises(ValueError):
        m.restore(z, files)
