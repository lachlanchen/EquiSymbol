"""Controlled CPU tests for selection and isolation. No measured answers."""

from dataclasses import asdict
from itertools import cycle
import json
import os

import pytest

from equisymbol import visual_reader as reader
from research.visual_dialogue import combined as check
import test_inline_glyphs_desk as fixtures

caller = fixtures.caller
book_stub = fixtures.book_stub
inline_desk = fixtures.inline_desk


def compare(x):
    return dict(passed=x, tests={"a": {"pass": x}})


def pool(hits=70):
    return dict(
        families=64,
        gain=True,
        binding=True,
        counts=dict(adapted=dict(all=dict(actual=dict(paired=hits)))),
    )


def eligible(flag=True):
    return dict(practical=flag, controls=True, eligible=flag)


@pytest.mark.parametrize(
    ("predict", "ordinary", "increment", "selected"),
    [
        (True, True, True, "predict"),
        (True, True, False, "answers"),
        (True, False, False, "predict"),
        (False, True, True, "answers"),
        (False, False, True, "untouched"),
    ],
)
def test_choice(predict, ordinary, increment, selected):
    decision = {
        "predict-untouched": compare(predict),
        "answers-untouched": compare(ordinary),
        "predict-answers": compare(increment),
    }
    both = dict(sign=pool(), word=pool(64))
    options = dict(split=eligible(), flat=eligible())
    assert check.choose(decision, both, options)[:4] == (selected, True, "split", True)
    options["split"] = eligible(False)
    both["word"] = pool(63)
    assert check.choose(decision, both, options)[:4] == (selected, False, "flat", True)
    options["flat"] = eligible(False)
    assert check.choose(decision, both, options)[:4] == (
        selected,
        False,
        "split",
        False,
    )
    del both["word"]
    with pytest.raises(ValueError):
        check.choose(decision, both, options)


def test_release(tmp_path):
    p = tmp_path / "result"
    edition = reader.Edition(
        "untouched", None, "1" * 64, "2" * 64, "split", "3" * 64, True, False
    )
    assert "experimental" in edition.describe(True)
    assert "Mixed" not in edition.describe(False)
    doc = dict(
        format=reader.FORMAT, edition=asdict(edition), isolation=dict(passed=True)
    )
    p.write_text(json.dumps(doc))
    assert reader.Edition.checked(p) == edition
    for failure in (
        {**doc, "isolation": {"passed": False}},
        {**doc, "edition": {**doc["edition"], "book_weights": "?!"}},
        {**doc, "edition": {**doc["edition"], "writer": "predict"}},
    ):
        p.write_text(json.dumps(failure))
        with pytest.raises(ValueError):
            reader.Edition.checked(p)


def test_leak():
    same = dict(
        ink=0,
        text="x",
        stop=2,
        steps=2,
        closed=True,
        page=0,
        question=0,
        reused=33,
        **{"answer.eqg": "q", "marks.eqg": "m", "answer.png": "p"},
    )
    changed = dict(same, page=1)
    assert check.isolation([same, same, same, changed])["passed"]
    for k in same:
        assert not check.isolation([same, dict(same, **{k: None}), same, changed])[
            "passed"
        ]
    assert not check.isolation([same] * 4)["passed"]


@pytest.mark.skipif(
    os.getenv("EQUISYMBOL_DESK_TEST") != "1", reason="requires local book and Chromium"
)
def test_two_windows(inline_desk, monkeypatch, tmp_path):
    from equisymbol.visual_dialogue import network, prompt, layout, library

    lib = inline_desk[0]
    model = lib.model
    # The same two schedules across both tabs make interference observable.
    actions = cycle(
        [*model.proc.tokenizer.encode("牛", add_special_tokens=False), prompt.END]
    )
    quotes = cycle([1, 0])

    def choose(trunk, h):
        result = h.new_zeros((len(h), 151936))
        result[:, next(actions)] = 15
        return result

    def select(trunk, codes, h):
        result = h.new_zeros((len(h), 10))
        result[:, next(quotes)] = 15
        return result

    monkeypatch.setattr(network, "projector", choose)
    monkeypatch.setattr(library, "score", select)
    monkeypatch.setattr(layout, "read", lambda _, img: layout.Page.take(img, []))
    result = check.exercise(model, lib, tmp_path)
    assert result["isolation"]["passed"] and result["mixed"]["reused"]
    assert len(result["books"]) == 4 and all(r["marks"] == 1 for r in result["books"])
