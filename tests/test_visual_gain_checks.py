from pathlib import Path
import numpy as np
import pytest
from research.visual_gain import collect, grade, fit
from research.visual_gain import roster as q
from research.visual_dialogue import common as c


def test_guard(monkeypatch, tmp_path):
    monkeypatch.setattr(q, "E", tmp_path)
    monkeypatch.setattr(collect, "OUT", tmp_path / "out")
    monkeypatch.setattr(collect, "HOME", tmp_path / "home")
    path = tmp_path / "cal-freeze.json"
    pin = c.save(
        path,
        dict(
            bindings={},
            part="cal",
            fit=None,
            planes="a",
            arms={"predict": "x"},
            replay={"predict": {}},
        ),
    )
    with pytest.raises(ValueError):
        collect.targets("cal", pin)
    with pytest.raises(ValueError):
        collect.targets("visual", pin)


def test_labels():
    mapped = grade.names(
        dict(
            metrics={"predict": {"ok": 1}, "answers": {"ok": 2}},
            paired={"predict-answers/picture": 1, "answers-modalities": 2},
        )
    )
    assert mapped["metrics"] == {"adaptive": {"ok": 1}, "predict": {"ok": 2}}
    assert mapped["paired"] == {"adaptive-predict/picture": 1, "predict-modalities": 2}
    assert Path(q.E).name == "visual-gain"


def test_families():
    # Four perfect segments on one document have weight one, like a singleton.
    def row(i):
        return dict(
            family=i,
            active=i == 0,
            agreement=dict(stop=True),
            scores={
                a: dict(
                    score=float(i == 0 and a == "adaptive"),
                    exact=False,
                    clean=True,
                    blank=False,
                    stop="close",
                    feedback=2,
                )
                for a in ("untouched", "predict", "adaptive")
            },
        )

    data = [row(i) for i in range(100)] + [row(0) for _ in range(3)]
    out = grade.compare_docs(data)
    assert out["metrics"]["adaptive"]["doc_mean"] == 0.01
    assert np.isclose(out["metrics"]["adaptive"]["segment_mean"], 4 / 103)
    assert out["paired"]["adaptive-untouched"]["wins"] == 1
    assert out["change"]["on"]["n"] == 4


def test_recover_batch():
    x = [dict(id="a"), dict(id="b")]
    u = [dict(row=1, id="b"), dict(row=0, id="a")]
    assert fit.ordered(x, u) == u[::-1]
    with pytest.raises(ValueError):
        fit.ordered(x, [u[1], u[1]])
    assert np.allclose(
        collect.plan_flags(np.array([[0, 0], [2, 0]]), np.array([0.5, 1.0, 0.25])),
        [0.25, 0.75],
    )
