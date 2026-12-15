"""A drawn mark and an observed mark have different evidential status."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from PIL import Image

from equisymbol import Copy, Folio, Glyph, Pieces
from equisymbol.pipeline import Pipeline, Response
from radial.ilm.language import Lens, Reply
from radial.ilm.library import Entry, Reference, Visit
from radial.stream_scroll import Address


def selection(tape, start, stop):
    selected = Folio(tape.cells[start:stop])
    return Copy(tape.fingerprint, Address(start, stop - start).pack(), selected.fingerprint)


def generation(items):
    return Reply(
        Folio(tuple(g for g, _ in items)),
        Lens((None,) * len(items)),
        "stop",
        tuple(d for _, d in items),
    )


def lift(field, pos):
    return dict(field=field, position=pos, action="lift")


def test_observation_and_edit_remain_separate():
    pipe = Pipeline()
    g = Glyph.from_image(Image.new("RGB", (7, 5), (33, 51, 9)))
    p = pipe.prepare(Pieces.external([b"hi"]), g, "山")
    assert pipe.prepare(p) is p
    q = pipe.prepare("abc")
    assert p.original.projection.cells == ("h", "i", None, "山")
    assert p.working.projection.holes == (0, 1, 2, 3)
    intact = Response(q, p, selection(p.working, 1, 4).apply(p.working))
    assert intact.spelling().holes == (1,)
    assert intact.evidence.cells[1] == g
    s = p.replace(2, q.working.cells[0])
    a = selection(s.working, 1, 4).apply(s.working)
    r = Response(q, s, a)
    assert r.status == "quoted"
    assert r.visual != r.evidence and r.evidence == intact.visual
    assert r.citations[1].changed and r.spelling().text == "ia山"
    assert r.locate(0)["pieces"] and r.locate(1)["field"] == "source"
    assert r.locate(2)["position"] == 3
    assert r.citations[1].record()["observed"] == g.digest
    assert not r.citations[0].changed
    for i in [False, -1, 3]:
        with pytest.raises(ValueError):
            r.locate(i)
    for wrong in (None, q, p):
        with pytest.raises(ValueError):
            Response(q, wrong, a)
    with pytest.raises(ValueError):
        Response(q, s, replace(a, origin=tuple(reversed(a.origin))))


def test_mixed_lift_draw_and_missing_spelling():
    pipe = Pipeline()
    q = pipe.prepare("en")
    p = pipe.prepare("山水")
    w = p.replace(0, q.working.cells[0])
    g = Glyph.from_image(Image.new("L", (7, 5), 1))
    answer = generation(
        [
            (q.working.cells[1], lift("question", 1)),
            (g, dict(action="draw")),
            (w.working.cells[0], lift("source", 0)),
        ]
    )
    r = Response(q, w, answer)
    assert r.status == "generated" and r.spelling().cells == ("n", None, "e")
    assert r.locate(0)["field"] == "question" and r.locate(1) is None
    assert r.evidence.cells == (q.working.cells[1], g, p.working.cells[0])
    assert pipe.prepare(r.evidence).working.cells == r.evidence.cells


@pytest.mark.parametrize(
    "origin",
    [
        lift("source", -1),
        lift("source", True),
        lift("source", 2),
        lift("bogus", 0),
        lift("question", 0),
        lift("source", 0),
        dict(action="draw", field="question"),
        dict(action="infer"),
        dict(action="lift", field="source"),
    ],
)
def test_bad_origin_rejected(origin):
    pipe = Pipeline()
    q = pipe.prepare("ab")
    s = pipe.prepare("xy")
    with pytest.raises(ValueError):
        Response(q, s, generation([(s.working.cells[1], origin)]))


def test_combined_dictionary_coordinates_and_missing_request():
    pipe = Pipeline(writer="fixture", correction=None)
    q = pipe.prepare("ab")
    edited = q.replace(0, q.working.cells[1])
    page = pipe.prepare("水山").working.visual
    ref = Reference(edited.working.visual, selection(edited.working, 0, 1), 0.8, 0.1)
    gap = pipe.prepare("\n\n").working.visual

    def write(prompt, **options):
        assert prompt.cells == page.cells + gap.cells + edited.working.cells
        return generation([(c, lift("question", i)) for i, c in enumerate(prompt.cells)])

    pipe.model = SimpleNamespace(stream=pipe.layer.stream, write=write)
    pipe._selector = SimpleNamespace(visit=lambda v: Visit(ref, Entry(page, "book")))
    r = pipe.consult(edited, pictures_only=True)
    assert r.evidence.cells == page.cells + gap.cells + q.working.cells
    assert [c.field for c in r.citations] == ["source"] * 2 + ["separator"] * 2 + ["question"] * 2
    assert [c.position for c in r.citations] == [0, 1, 0, 1, 0, 1]
    assert r.locate(2) is None and r.locate(4)["position"] == 0
    assert r.citations[4].changed
    assert pipe.consult(edited, locate_only=True).status == "located"
    with pytest.raises(ValueError):
        replace(r, source=q)
    pipe._selector = SimpleNamespace(visit=lambda v: Visit(ref, None))
    absent = pipe.consult(edited)
    assert absent.status == "absent" and absent.evidence is absent.visual is None
    assert not absent.citations and absent.reply is absent.source is None
    with pytest.raises(LookupError):
        absent.spelling()


def test_explicit_switches():
    with pytest.raises(ValueError):
        Pipeline(correction="surprise")
    pipe = Pipeline()
    with pytest.raises(ValueError):
        pipe.consult("ab")
    with pytest.raises(ValueError):
        pipe.consult("ab", maximum=True)
    with pytest.raises(TypeError):
        pipe.consult("ab", locate_only="off")
    with pytest.raises(TypeError):
        pipe.write("ab", pictures_only="no")
