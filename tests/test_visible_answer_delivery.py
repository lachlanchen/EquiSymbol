import copy

import pytest
from research.visible_answer import score as s, write as w


def proposal(text, start, end):
    return dict(
        record=dict(visible="ink", text=text, stop="close", valid=True),
        read={k: text[start:end] for k in w.METHODS},
        selected_ink={k: dict(start=start, stop=end) for k in w.METHODS},
    )


def test_no_score_for_incomplete_or_accidental_part_of_another_number():
    call = proposal("125", 0, 2)
    result, errors = s.grade("en", call, "12")
    assert not result["visual"] and not result["occurs"]
    assert errors["visual"] == "cut_out_of_a_larger_unit"
    call = proposal("= 12 元", 1, 5)
    result, errors = s.grade("zh", call, "12")
    assert result["visual"] and result["occurs"] and not result["strict"]
    call["record"]["stop"] = "cap"
    call["read"] = {}
    result, errors = s.grade("zh", call, "12")
    assert not any(result.values())
    call = proposal("A. explanation", 0, 1)
    result, errors = s.grade("science", call, "A")
    assert result["position"] and not result["strict"] and result["relaxed"]


def population():
    return [
        dict(group=g, id=f"{g}{n}", frame=f"{g}{n}{v}", view=v, split="test")
        for g in w.GROUPS
        for n in range(256)
        for v in ("plain", "second")
    ]


def test_transfer_excludes_used_144_and_mismatched_prints():
    data = population()
    cases = w.reserve(data, data, {"en1", "zh1"})
    assert len(cases) == 672
    assert {d["id"] for d, _ in cases} == {
        f"{g}{n}" for g in w.GROUPS for n in range(144, 256)
    }
    with pytest.raises(AssertionError):
        w.reserve(data, data, {"zh144"})
    moved = copy.deepcopy(data)
    moved[512]["frame"] = "wrong"
    with pytest.raises(AssertionError):
        w.reserve(data, moved, set())


def test_joint_thresholds_use_paired_questions():
    rows = [
        dict(id=i, group="science", turns={"choice": proposal("B. example", 0, 1)})
        for i in range(112)
        for j in range(2)
    ]
    for r in rows:
        call = r["turns"]["choice"]
        call["record"]["feedback"] = [1]
        call.update(plan={"used": "photo"}, seconds=1.0)
        for k in w.METHODS:
            call["selected_ink"][k]["seconds"] = 0.003
    rows[0]["turns"]["choice"]["record"]["valid"] = False
    a = s.summary(
        rows, dict.fromkeys(range(112), "B"), dict.fromkeys(range(112), False), "choice"
    )
    assert a["both"]["visual"] == a["plain"]["visual"] == 111
    assert a["second"]["visual"] == 112
    assert a["paired"]["position"]["ci"] == [0.0, 0.0]
    assert a["paired"]["strict"]["wins"] == 111
