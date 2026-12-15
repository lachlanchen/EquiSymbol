from dataclasses import replace
from types import SimpleNamespace

import pytest

from radial.ilm.library import Collection, Entry, Library, Visit
from radial.ilm.workbench import ILM
from radial.ilm.language import Lens, Reply
from radial.stream_folio import Folio, Glyph


def mark(x):
    return Glyph(1, 1, bytes([1, 2, x, 255]))


a, b, c, d = (mark(i) for i in range(4))
field = Folio((a, b, c, d))
title = Folio((b, c))
record = Folio((d, d, a))


class Pick:
    def select(self, input):
        assert input == input.strip_labels()
        return SimpleNamespace(
            field="question",
            begin=1,
            end=3,
            chosen=input.take((1, 2)),
            probability=0.4,
            next_probability=0.2,
        )


def test_select_only_pixels_and_one_probe():
    probe = []

    def lookup(t):
        probe.append(t)
        return Entry(record, "1")

    model = Library(Pick(), lookup)
    original = model.model.stream(field)
    r = model.visit(original)
    assert r.reference.copy.apply(original).visual == title
    assert r.prompt(Folio((b,))) == Folio(record.cells + (b,) + field.cells)
    assert probe == [title]
    changed = original.replace(2, b)
    with pytest.raises(ValueError):
        r.reference.copy.apply(changed)
    assert model.select(changed).title == Folio((b, b))
    assert probe == [title]
    with pytest.raises(ValueError):
        replace(r.reference, probability=float("nan"))
    with pytest.raises(ValueError):
        replace(r.reference, copy=replace(r.reference.copy, packet=b"x"))
    with pytest.raises(ValueError):
        Visit(r.reference, record)


def test_collection():
    x = Collection([(title, record), (title, record)])
    assert len(x) == 1
    with pytest.raises(ValueError):
        Collection([(title, record), (title, field)])
    model = Library(Pick(), x)
    assert model.visit(field).entry.page == record
    with pytest.raises(LookupError):
        model.write(Folio((a, a, c, d)))


def test_wrong_title_rejected():
    class Incorrect(Pick):
        def select(self, q):
            r = super().select(q)
            r.chosen = Folio((a, a))
            return r

    with pytest.raises(ValueError):
        Library(Incorrect(), lambda _: None).visit(field)


def test_page_visible_to_writer():
    class Pen:
        def write(self, q, p, **opts):
            assert q.strip_labels() == q and q.cells[:3] == record.cells
            assert q.cells[-4:] == field.cells and p is None
            return Reply(
                Folio(q.cells[:1]),
                Lens((None,)),
                "eos",
                (dict(action="lift", field="question", position=0),),
            )

    model = Library(Pick(), Collection([(title, record)]), model=ILM(pen=Pen()))
    r = model.write(field)
    assert r.visual == Folio((d,)) and r.projection.cells == (None,)
