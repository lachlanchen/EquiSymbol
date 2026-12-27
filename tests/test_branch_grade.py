"""The raw panels, two-eye criterion, mask interventions and group bootstrap."""

import numpy as np
from research.branch_reading import grade, recount, timing


def test_gate_and_resampling(monkeypatch):
    cases = []
    key = []
    views = []
    draws = []
    for i in range(8):
        pid = str(i // 2)
        cases.append(
            dict(
                id=str(i),
                doc=pid,
                genre="m",
                fields=["清晨", "何时", "清晨", "中午", "晚上"],
            )
        )
        key.append(dict(id=str(i), doc=pid, index=i % 2))
        for face in (0, 1):
            arms = {}
            for k in grade.NAMES:
                pick = 0 if k == "both" else (i + face if k == "full" else i) % 2
                if k == "reverse":
                    pick = 2 - pick
                scores = [float(j == pick) for j in range(3)]
                arms[k] = dict(
                    stop="complete",
                    work=15,
                    choice=pick,
                    scores=scores,
                    answer="x",
                    tie=False,
                )
            views.append(dict(id=str(i), face=face, arms=arms))
            draws.append(
                dict(id=str(i), face=face, ink={k: (i != 5 or face == 0) for k in arms})
            )
    inputs = {"predictions.gz": views, "visual.gz": draws, "private.gz": key}
    monkeypatch.setattr(grade.c, "consume", lambda path, pin: iter(inputs[path.name]))
    monkeypatch.setattr(grade.release, "questions", lambda *_: cases)
    monkeypatch.setattr(
        recount.reserve,
        "records",
        lambda *_: (
            (
                None,
                {s: r[s] for s in ("id", "doc", "genre")},
                r["fields"],
                r["fields"][2 + y["index"]],
            )
            for r, y in zip(cases, key)
        ),
    )
    params = (
        dict(roster="x", files={"predictions.gz": 0}),
        dict(visual=0),
        dict(files={"private.gz": 0, "questions.gz": 0}),
    )
    rows = list(grade.evidence(*params))
    info = grade.summary(rows)
    assert info["arms"]["shared"]["solved"] == 7
    assert info["arms"]["shared"]["index_both"] == 8
    assert info["arms"]["full"]["solved"] == 0
    assert info["checks"]["reverse"]["matches"] == 16
    assert info["checks"]["reverse"]["proven"] == 16
    assert sum(r["absent"] for r in rows) == 4
    inputs["questions.gz"] = cases
    recount.recount([(p, v) for p, _, v in recount.reading(*params)], info)


def test_rotate():
    a = np.arange(1, 129, dtype=np.int64)
    ns = np.stack([np.stack((i * a, 3 * i * a, 5 * i * a)) for i in (10, 20, 1)])
    r = timing.bootstrap(ns)
    assert r["intervals"]["repeat"] == dict(ratio=3.0, ci=[3.0, 3.0])
    assert r["intervals"]["full"]["ci"] == [5.0, 5.0]
