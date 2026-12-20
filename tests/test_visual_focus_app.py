from types import SimpleNamespace as NS

from equisymbol.visual_dialogue import fovea as f, subject, shape_names as s, focus, ink
from research.visual_focus import questions


def test_no_language_call_when_address_clear(monkeypatch):
    photo, pos = questions.imprint("木字", False, 0, 0)
    box, g = f.extract(photo, *pos)
    match = s.Reading("木", 1.0, 0.73, False, *map(round, pos), 20)
    hit = subject.Point(f.Where(*pos, 0.99, 0.98), box, g, match)
    reader = focus.Focused(
        NS(
            about=dict(extra_parameters=1),
            book=None,
            update=None,
            writer=None,
            model=NS(trunk=None, proc=None),
        ),
        NS(read=lambda im: hit),
        dict(parameters=2),
    )
    view = NS(picture=photo, plane=None)
    assert reader.first(view)[1].text == "木"
    assert reader.about["extra_parameters"] == 3
    reader.locator = NS(read=lambda im: subject.Point(hit.where, box, g, None))
    monkeypatch.setattr(focus.library, "titles", lambda *a: [123])
    assert reader.first(view)[1] == 123


def test_unreadable_shape_still_in_export(tmp_path):
    im = ink.snapshot("木")
    box, g = f.extract(im, 36.0, 38.0)
    point = subject.Point(f.Where(36.0, 38.0, 0.9, 0.8), box, g, None)
    answer = NS(
        record=lambda: {"name": "?"},
        displayed=focus.Carrier.make(focus.lexicon(), point.stream),
        raw=point.stream,
    )
    view = focus.session.View(im, NS(length=50), None, None)
    reading = focus.Reading(view, answer, "title_absent", None, None, {}, False, point)
    data, files = reading.export({})
    assert not data["focus"]["used"] and "answer.eqg" not in files
    assert (
        focus.Carrier.receive(focus.lexicon(), files["focus.eqg"]).ink == point.stream
    )
    path = tmp_path / "output"
    focus.exchange.save(path, data, files)
    assert (path / "focus.png").read_bytes() == focus.png(g.original())
