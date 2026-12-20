from copy import deepcopy
import pytest
from equisymbol.form_room import present
from equisymbol.visual_dialogue import ink, reading
from research.reading_intention import visit
from test_reading_intention_forms import example, resolver


def test_verified_dialogue_shapes_and_order(monkeypatch):
    title = "Z"
    q = "Please show Z"
    got = resolver(example()).interpret(q)
    expected = list(zip(("first", "second"), got.glyphs.ink.cells, strict=True))
    monkeypatch.setattr(visit.examples, "ordered", lambda *args: expected.copy())
    data = dict(drawing=present(got))
    view = got.question.picture()
    for reverse in (False, True):
        result = visit.verify(data, None, title, reverse, view)
        assert result["exact"] is (not reverse)
    broken = deepcopy(data)
    broken["drawing"]["forms"].reverse()
    with pytest.raises(AssertionError):
        visit.verify(broken, None, title, False, view)
    assert not visit.verify({}, None, title, False, view)["exact"]


def test_all_known_typed_questions_present_the_same_picture():
    for title in visit.examples.TITLES:
        text = visit.examples.request(title, False)
        img = reading.take(text).picture()
        assert ink.visual_hash(img) == ink.visual_hash(ink.snapshot(text))
    assert len(visit.c.pins(visit.CODE)) == len(visit.CODE)


def test_pair_gate_includes_every_attempt():
    rows = [
        dict(
            subject=k,
            reverse=rev,
            elapsed=0.2,
            stop="stop",
            answer=None,
            right_entry=True,
            exact=True,
        )
        for k in visit.examples.TITLES
        for rev in (False, True)
    ]
    assert visit.counts(rows)["pairs"] == 12
    rows[1]["exact"] = False
    out = visit.counts(rows)
    assert not out["first_pair"] and out["pairs"] == 11
    with pytest.raises(ValueError):
        visit.counts(rows[1:])
