"""The action, question and answer cross the same public print boundary."""

from types import SimpleNamespace
import pytest

from equisymbol import reading_table as room
from equisymbol.visual_dialogue import reference_action as act, reading
from research.when_to_read import grade
import test_ilm_memory as fixture

loaded, desk = fixture.loaded, fixture.desk


def test_constant_label_preferences():
    # A is always preferred over B. The signed action is still identifiable.
    a = act.Choice((13, 0), (9, 0))
    b = act.Choice((8, 0), (12, 0))
    assert a.book and not b.book and a.margin == -b.margin == 2
    assert not act.Choice((9, 3), (8, 2)).book
    assert act.alternatives()[0] != act.alternatives()[1]
    with pytest.raises(ValueError):
        act.Choice((1, 2), (3, float("nan")))


@pytest.mark.parametrize("letter", ["A", "B"])
def test_public_letter(letter):
    packet = act.carrier(letter == "A", [32, 33])
    assert reading.restore({"glyphs.eqg": packet}).spelling() == letter
    with pytest.raises(ValueError):
        act.carrier(False, [32, 32])


def test_no_user_page_interception(desk, monkeypatch):
    tab = room.Tab(desk, None, True)
    msg = dict(
        op="write",
        version=tab.epoch,
        tab=tab.token,
        autobook=True,
        sight=True,
        input={"kind": "text", "value": "Who?"},
        limit=2,
    )
    seen = []

    def call(*args):
        seen.append(args)
        value = act.Choice((1, 4), (3, 1))
        return value, act.carrier(value.book, [32, 33])

    monkeypatch.setattr(act, "decide", call)
    for new in (
        dict(follow=True),
        dict(shelf=True),
        dict(sight=False),
        dict(mode="illustrate"),
        dict(arm="ink"),
        dict(mode="evidence"),
        dict(version=-1),
        dict(autobook=1),
        dict(limit=513),
        dict(caption="Hello"),
    ):
        with pytest.raises(ValueError):
            tab.act(msg | new, None)
    tab.slot["page"] = object()
    with pytest.raises(ValueError):
        tab.act(msg, None)
    tab.slot["page"] = None
    assert not seen
    result = tab.act(msg, lambda m: None)
    assert len(seen) == 1
    assert result["answer"]["trace"]["reference_action"]["action"] == "ordinary"
    assert result["answer"]["mode"] == "ask"
    with pytest.raises(ValueError):
        tab.act(msg, None)
    assert len(seen) == 1
    tab.close()


def test_call_book_and_damaged_action(desk, monkeypatch):
    tab = room.Tab(desk, None, True)
    msg = dict(
        op="write",
        version=tab.epoch,
        tab=tab.token,
        sight=True,
        input={"kind": "text", "value": "How did this change?"},
        limit=2,
    )
    value = act.Choice((6, 3), (0, 3))
    a, b = (act.carrier(x, [32, 33]) for x in (True, False))
    monkeypatch.setattr(act, "decide", lambda *args: (value, b))
    with pytest.raises(ArithmeticError):
        tab._decision(msg)
    monkeypatch.setattr(act, "decide", lambda *args: (value, a))
    for shelf in (None, SimpleNamespace()):
        desk.app.library = shelf
        routed, decision = tab._decision(msg)
        assert decision["letter"] == "A" and decision["action"] == "book"
        assert routed["mode"] == "illustrate" and routed["shelf"] == (shelf is not None)
        assert routed["input"] == msg["input"] and "mode" not in msg
    tab.close()


def test_complete_family():
    rows = [
        dict(
            family=str(i),
            language=lang,
            book=label,
            calls=(label if i != 5 else False, True, False),
            ties=(False, False, False),
        )
        for i in range(16)
        for lang in ("zh", "en")
        for label in (True, False)
    ]
    table = grade.families(rows)
    assert table["correct"] == {"both": 15, "book_first": 0, "book_last": 0}
    assert table["comparisons"]["book_first"]["gains"] == 15
    assert table["comparisons"]["book_last"]["ci"][0] > 0.60
    with pytest.raises(ValueError):
        grade.families(rows[1:])


def test_paired_transformer_forward(desk):
    base = desk.app._gate.base
    original = reading.take("What is a cliff?")
    a = room.reading_edition.question(base.proc, original)
    b = room.reading_edition.question(base.proc, reading.restore(original.assets()))
    first, mark = act.decide(base.net, base.proc, a)
    assert act.decide(base.net, base.proc, b) == (first, mark)
    assert reading.restore({"glyphs.eqg": mark}).spelling() == (
        "A" if first.book else "B"
    )
