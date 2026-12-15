"""The two scoring programs operate on disjoint information until the output seal."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from radial.ilm.evidence import measure
from research import grade_ilm_evidence as score

replay = score.audit


def test_authorization(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "OUT", tmp_path / "audit.json")
    with pytest.raises(FileNotFoundError):
        score.admitted("x", "y")
    replay.OUT.write_text("{}")
    with pytest.raises(ValueError):
        score.admitted("x", "y")
    assert isinstance(replay.OUT, Path)


def test_separate_logits():
    for n in (4, 137, 782):
        gen = np.random.default_rng(n)
        original = gen.normal(size=(n, 66)).astype("f")
        h = gen.normal(size=96)
        spans = [(n // 2 + 1, n), (0, n // 2)]
        expected = measure(original, h, spans)
        full, peak, (i, j), winning, hit = replay.reduce_regions(original, h, spans)
        np.testing.assert_allclose(full, expected.log_mass, rtol=0, atol=1e-11)
        np.testing.assert_allclose(peak, expected.log_peak, rtol=0, atol=1e-11)
        assert (i, j) == (expected.best.span.start, expected.best.span.stop)
        assert winning == pytest.approx(expected.best.log_probability)
        assert hit == expected.containing


def case():
    return dict(
        index=0,
        doc=0,
        status="ok",
        overlap=False,
        bounds=[[0, 50], [51, 168]],
        ranks=dict(first=[0, 1], longest=[1, 0], overlap=[1, 0]),
        arms={
            k: dict(
                tape=dict(question=dict(free=dict(left=77, right=80), containing=1)),
                ranks=dict(mass=[1, 0], peak=[0, 1], erased=[0, 1], lift=[1, 0]),
            )
            for k in score.run.ARMS
        },
    )


def test_free_and_selected_not_interchangeable():
    r = case()
    grade = score.wiki(r, [0, 1])
    p = grade["points"]
    assert p["long.mass"] == (1, 1.0) and p["long.peak"] == (0, 0.5)
    assert p["long.containing"] == (1, None) and p["long.free"] == (0, None)
    assert grade["long"] and not score.wiki(r, [1, 1])["long"]
    assert all(not v[0] for v in score.wiki(r, [0, 0])["points"].values())
    gone = score.wiki({**r, "status": "font"}, [0, 1])
    assert all(not v[0] for v in gone["points"].values())
    other = deepcopy(grade)
    other["doc"] = 1
    other["points"]["long.mass"] = (0, 0.5)
    stats = score.summary([grade, grade, other])
    assert stats["documents"] == 2 and stats["n"] == 3
    diff = stats["comparisons"]["long.mass - first"]
    assert diff["interval"] == [0.0, 1.0] and diff["difference"] == pytest.approx(2 / 3)
    assert stats["judgments"]["long.mass"] == dict(correct=2, mrr=5 / 6)
    assert stats["judgments"]["long.free"]["mrr"] is None
