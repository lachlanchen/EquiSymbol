import pytest
from types import SimpleNamespace

from research.visual_retention import report as r, selection as s, collect


def test_native_grades_preserve_denominators():
    def record(text, stop):
        return dict(text=text, stop=stop, valid=True)

    assert r.rate("arc", record(" Ｂ ", "close"), ["B"])["hit"]
    assert not r.rate("arc", record("B.", "stop"), ["B"])["hit"]
    assert not r.rate("arc", record("B", "cap"), ["B"])["hit"]
    assert r.rate("mgsm", record("x\n1,200.0", "stop"), ["1200"])["hit"]
    assert not r.rate("mgsm", record("1200 units", "stop"), ["1200"])["hit"]
    assert not r.rate("mgsm", None, ["0"])["hit"]
    ref = SimpleNamespace(instruction_id_list=["a", "b"], prompt="x")
    assert r.rate("ifeval", None, ref)["instructions"] == 2

    def fn(*args):
        return SimpleNamespace(
            follow_all_instructions=True, follow_instruction_list=[True, True]
        )

    api = SimpleNamespace(
        test_instruction_following_strict=fn, test_instruction_following_loose=fn
    )
    assert r.rate("ifeval", record("abc", "stop"), ref, api)["hit"]


def test_fixed_overlap():
    cases = [
        ("q1", "A A", [], True),
        ("q2", "中", ["hi"], False),
        ("q3", "abc", [], True),
    ]
    fit = [dict(page="YAA_", answer="AB", question="c Hi")]
    assert s.matches(cases, fit) == {"q1", "q2"}
    assert s.stem({"label": ["A", "B"], "text": ["C", "D"]}, "choose").splitlines()[
        1:3
    ] == ["A. C", "B. D"]


def test_batches_independent_missing_photo():
    rows = [
        dict(
            task="arc",
            i=i,
            views=dict(typed={"n": 18 - i}, picture={"n": 18} if i else None),
        )
        for i in range(18)
    ]
    groups = list(collect.batches(rows))
    assert [len(g) for _, g in groups] == [16, 2, 16, 1]
    assert [g[0]["i"] for _, g in groups] == [17, 1, 1, 17]
    assert r.paired([1, 0], [0, 1])["ci95"] == [-1, 1]
    with pytest.raises(ValueError):
        r.open_all("")
