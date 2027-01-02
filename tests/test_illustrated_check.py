"""A changed answered drawing or occurrence must fail even with correct text."""

from copy import deepcopy

import pytest

from research.illustrated_port.check import compare


def fixture():
    signals = [
        dict(
            language=s,
            order=i,
            target=j,
            source=s + str(i),
            answer=s + str(i ^ j),
            locations=[2, 9],
            index=[2, 9][j],
        )
        for s in ("en", "zh")
        for i in (0, 1)
        for j in (0, 1)
    ]

    def p(value):
        return dict(sha=value)

    notice = {k: p(k) for k in ("answer", "citation", "question", "source")}
    calc = [
        dict(mode=mode, lang=lang, reply=mode + lang, stop="eos")
        for mode in ("number", "work")
        for lang in ("en", "zh")
    ]
    score = dict(source=p("source"), answer=p("translation"))
    doc = dict(
        authored=dict(answers=signals),
        calculation=calc,
        previous=dict(notice0=notice, translation=score),
        web=dict(
            displays={
                name: dict(spacing={"answer": "a"}) for name in ("desktop", "phone")
            }
        ),
    )
    results = dict(
        first=notice,
        last=notice,
        translate=score,
        again=dict(source=p("translation")),
        spaces=dict(source=p("test")),
    )
    for r in signals:
        name = r["language"] + "-" + str(r["order"])
        key = name + "-" + str(r["target"])
        results[name] = dict(source=p(r["source"]))
        results[key] = dict(
            candidates=r["locations"],
            source=p(r["source"]),
            index=r["index"],
            answer=p(r["answer"]),
            citation=p(r["answer"]),
            stop="single_selection",
            bounds=[r["index"], 1 + r["index"]],
        )
        if not r["order"] and not r["target"]:
            results[key + "-reopen"] = dict(source=p(r["answer"]))
    for member in calc:
        key = member["mode"] + "-" + member["lang"]
        value = p(member["reply"])
        results[key] = dict(answer=value, stop="eos")
        results[key + "-reopen"] = dict(source=value)
    return dict(calls=deepcopy(results), spacing={"answer": "a"}), doc


def test_complete():
    output, expected = fixture()
    assert len(output["calls"]) == 27
    assert compare(output, expected)["citation"] == 10


@pytest.mark.parametrize(
    "name,field",
    [
        ("en-0-0", "answer"),
        ("zh-1-0", "index"),
        ("zh-1-1", "bounds"),
        ("work-zh", "stop"),
        ("en-0-1", "citation"),
        ("last", "answer"),
    ],
)
def test_detect_corruption(name, field):
    output, expected = fixture()
    output["calls"][name][field] = None
    with pytest.raises((ValueError, AssertionError)):
        compare(output, expected)
