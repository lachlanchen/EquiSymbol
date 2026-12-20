from dataclasses import replace
from io import BytesIO
from threading import RLock
from types import SimpleNamespace as Obj

from PIL import Image
import pytest

from equisymbol.reading import Reader
from equisymbol.visual_dialogue import (
    chronology as order,
    intention,
    form_answer as f,
    reading,
)
from radial.ilm.tokens import Pieces, vocabulary
from radial.stream_folio import Glyph
from test_reading_intention_delivery import view
from test_illustrated_order import table


def example(reverse=False):
    source = table()
    answer = order.write(source, view(source), reverse)
    vote = intention.Decision((0.03, 0.05, 0.92) if reverse else (0.02, 0.94, 0.04))
    return order.Outcome(
        vote, "opened", None, Obj(complete=True, text=source.title), source, answer
    )


def resolver(event, operation="auto"):
    model = Obj(lock=RLock(), detector=None)
    books = Obj(model=model)
    reader = Reader(model, books)

    def ask(photo, explicit):
        assert explicit is (operation == "explicit")
        return event

    return f.Forms(reader, operation, "meaning", Obj(books=books, ask=ask))


def test_question_ink_to_answer_ink_and_back():
    api = resolver(example())
    text = "Read this mark"
    initial = api.interpret(text)
    record, files = initial.export()
    assert record["stop"] == "stop" and record["title"] == "Z"
    packet = reading.opaque(files["answer.eqg"])
    assert [x["row"] for x in record["rows"]] == [2, 1]
    assert packet == initial.glyphs.ink
    assert api.reader.ingest(initial.glyphs).glyphs == packet
    originals = Image.open(BytesIO(files["entry.png"]))
    for slot, g in zip(record["rows"], packet.cells, strict=True):
        assert Glyph.from_image(originals.crop(slot["box"])) == g
        assert slot["glyph"] == g.digest
    for q in [
        Pieces.native(list(vocabulary().encode(text))),
        reading.opaque(files["question/glyphs.eqg"]),
    ]:
        other, result = api.interpret(q).export()
        assert other["visual"] == record["visual"]
        assert files == result


def test_drawing_without_a_spelling_stays_visual():
    api = resolver(example(True), "explicit")
    packet = api.interpret("Draw").glyphs
    second = api.interpret(packet)
    assert second.question.glyphs == packet.ink
    assert second.question.spelling() is None
    assert second.export()[1]["question/glyphs.eqg"] == packet.payload


def test_no_action_and_no_such_entry_are_distinct():
    vote = intention.Decision((0.9, 0.05, 0.05))
    plain = order.Outcome(vote, "ordinary")
    assert resolver(plain).interpret("Ask") is None
    with pytest.raises(ValueError):
        resolver(plain, "explicit").interpret("Ask")
    miss = resolver(order.Outcome(vote, "title_absent"), "explicit").interpret("Ask")
    r, data = miss.export()
    assert r["stop"] is None and "answer.eqg" not in data and miss.glyphs is None
    assert not r["rows"]


def test_fails_closed_on_wrong_order_or_changed_page():
    x = example()
    bad = replace(x, result=replace(x.result, rows=x.result.rows[::-1]))
    with pytest.raises(ValueError):
        resolver(bad).interpret("Ask").export()
    x.result.page.paste("white", x.result.boxes[0])
    with pytest.raises(ValueError):
        resolver(x).interpret("Ask").export()


def test_qualification_and_active_model_required():
    record = dict(conditions=dict(ordinary=True), passed=True)
    panel = dict(candidate="photo", arms=dict(photo=record))
    report = dict(criteria=dict(auto=panel))
    assert f.selected(report, "auto") == "photo"
    record["conditions"]["ordinary"] = False
    with pytest.raises(ValueError):
        f.selected(report, "auto")
    panel["candidate"] = None
    with pytest.raises(ValueError):
        f.selected(report, "auto")
    owner = dict(
        model="predict",
        source="fixture",
        revision="x",
        base="B",
        adapter="W",
        detector="Y",
    )
    fit = dict(revision="x", base="B", threshold=intention.THRESHOLD)
    f.check_reader(owner, owner, fit)
    with pytest.raises(ValueError):
        f.check_reader({**owner, "adapter": "C"}, owner, fit)
