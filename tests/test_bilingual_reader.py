"""Transport checks on real cells without an optimizer or any task record."""

from types import SimpleNamespace
from base64 import b64decode
from threading import Event
import pytest
from equisymbol import bilingual_reader as br
from equisymbol.day import workbook as w, bilingual as ui
from equisymbol.day.desk import Cancelled
from equisymbol.reading_session import _Fixed
from equisymbol.window_system import Result
from equisymbol.uncertain_page import Reply
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio


def folio(t):
    return Folio.typed(t, lexicon().alphabet.spelling.tiles).strip_labels()


def trial(yes, unchanged):
    first = folio("7x5")
    actual = first if unchanged else folio("735")
    field = _Fixed(first, actual)
    question = folio("a")
    view = SimpleNamespace(original=field, question=question, windows=[0])
    result = Result(
        Reply(field.stream(1, 2), field.stream(1, 2, proposed=True), 1, 2, 0.37, field),
        1.0 if yes else 0.0,
        1.0,
        0,
        0,
        (),
        0.2,
    )
    return SimpleNamespace(read=lambda p, q: (result, view, None))


@pytest.mark.parametrize("yes", [True, False])
@pytest.mark.parametrize("unchanged", [True, False])
def test_genuine_ink_or_no_answer(yes, unchanged):
    rec = w.Record()
    out = ui.answer(trial(yes, unchanged), None, None, rec, None)
    assert out["gate"]["empty"] == 0.2
    assert set(rec.strips) == (
        {"page", "question"}
        | ({"answer"} if yes else set())
        | ({"original"} if yes and not unchanged else set())
        | ({"view"} if not unchanged else set())
    )
    assert out["action"] == ("quote" if yes else "declined")
    if yes:
        (pos,) = out["locations"]
        assert (pos["start"], pos["stop"]) == (1, 2)
        a = rec.strips["answer"]
        kind, paper = w.value(b64decode(rec.blobs[a["packet"]]), 256)
        assert kind == "glyphs" and paper == folio("x" if unchanged else "3")
        if not unchanged:
            assert rec.strips["original"]["text"] == "x"
    else:
        assert out["mass"] is None and not out["locations"]


def test_cancellation():
    done = Event()
    done.set()
    with pytest.raises(Cancelled):
        ui.answer(trial(True, True), 0, 0, w.Record(), done)


def test_manifest_guard(tmp_path):
    any_file = tmp_path / "reader.json"
    any_file.write_bytes(b"{}")
    with pytest.raises(ValueError):
        br.assets(any_file)


def test_desk_does_not_recycle_a_decline(monkeypatch):
    monkeypatch.setitem(w.READERS, "bilingual", ui.metadata())
    desk = w.Desk()
    desk.key = "bilingual"
    row = dict(
        mode="lens",
        reader=desk.key,
        page={"kind": "text", "data": "7x5"},
        question={"kind": "text", "data": "a"},
        previous=None,
    )
    for yes in [True, False, True]:
        desk.engine = trial(yes, True)
        result = desk.answer(row)
        assert ("answer" in result["strips"]) == yes
        assert result["release"] == br.PIN
    with pytest.raises(w.BadInput):
        desk.answer(dict(row, previous=row["question"]))
