from itertools import product
import numpy as np
import pytest
from research.fair_ink import oracle as o, assess
from research.visual_dialogue import common as c
from equisymbol.visual_dialogue import prompt


def test_mode_counterexample():
    groups = ((0, 1, 1),) * 3 + ((0, 1, 2),)
    r = o.optimum((334, 333, 333), groups)
    assert r["shift"] and not r["split"] and r["q"][0] < r["q"][2]
    assert r["gap"] < 1e-10 and r["power_gap"] < 1e-14
    assert o.optimum((1, 1, 1), groups)["split"]
    b = o.optimum((334, 333, 333), ((0, 1, 2),) * 4)
    assert not b["shift"] and not b["split"]


def test_optimization_against_brute_force():
    for counts in product(range(1, 4), repeat=2):
        for h in range(4):
            groups = ((0, 0),) * h + ((0, 1),) * (4 - h)
            p = np.asarray(counts) / sum(counts)
            q, f, g, _ = o.stationarity(p, groups)
            assert abs(g[1] - g[0]) < 1e-10
            assert all(
                f <= o.direct(p, np.array([z, 1 - z]), groups)[0] + 1e-14
                for z in np.arange(0.1, 1, 0.05)
            )
            assert np.allclose(q, o.optimum(counts, groups)["q"])


class Codec:
    def encode(self, x, **kw):
        return [ord(y) for y in x] if x != "<stop>" else [prompt.END]

    def decode(self, ids, **kw):
        return "".join(map(chr, ids)).replace("x", "X")


def test_annotation_and_terminal():
    e = prompt.PAD + 1
    assert assess.actions(Codec(), " a ") == (32, 97, 32, e)
    assert assess.actions(Codec(), "") == (e,)
    assert assess.actions(Codec(), "x") is None
    assert assess.actions(Codec(), "<stop>") is None
    path = [(1, 2, e), (1, e), (1, e)]
    h = o.histories(path, e)
    assert h[(1,)][e] == 2 and h[()][1] == 3
    with pytest.raises(ValueError):
        o.histories([(1, e, 2, e)], e)
    with pytest.raises(ValueError):
        o.histories([(2,)], e)
    maps = {k: [{1: 2, 2: 0, e: 1}] * 3 for k in o.FORMS[:2]}
    r = o.measure(path, maps, e)
    assert r["fixed"] == 2 and r["branching"] == 1 and r["branch_visits"] == 3
    assert r["steps"] == 7 and not r["first_branch"]
    assert r["methods"]["flat"]["excess"] == pytest.approx(
        o.optimum((2, 1), ((0, 1),) * 4)["bits"]
    )


def test_complete_question_and_paired_sampling():
    ids = {ord(ch): i for i, ch in enumerate("abc")}
    shared = {**ids, ord("b"): 2}
    tables = {"physical": [shared] * 3, "shuffle": [ids] * 3}
    inp = dict(question=c.digest("a"), id=1, image_id=5, rgb="hash")
    ref = dict(
        question="a",
        image_id=5,
        question_id=1,
        answers=["a"] * 4 + ["b"] * 3 + ["c"] * 3,
    )
    rows, missing = assess.population(
        [inp] * 3,
        [ref, dict(ref, answers=["x"] + ["b"] * 9), dict(ref, answers=[""] * 10)],
        Codec(),
        tables,
    )
    assert len(rows) == 2 and missing == 1
    data = o.summarize(rows, 151)
    assert data["photographs"] == 1 and data["n"] == 2
    assert data["steps"] == 30 and data["first_branch"] == 1
    f = data["paired"]["physical-flat"]
    assert f["positive"] + f["negative"] == 1
    assert f["mean"] == f["lower"] == f["upper"]
    assert data["paired"]["physical-shuffle"] == f
    with pytest.raises(ValueError):
        assess.population([inp], [dict(ref, answers=["b"] * 9)], Codec(), tables)
    with pytest.raises(ValueError):
        assess.population([inp], [dict(ref, question_id=0)], Codec(), tables)
