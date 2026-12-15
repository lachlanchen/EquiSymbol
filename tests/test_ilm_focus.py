"""Boundary and provenance tests without loading a writer checkpoint."""

from dataclasses import replace
import pytest
from equisymbol import Glyph, Folio
from radial.ilm.focus import PageWriter, CUE
from radial.ilm.language import Reply, Lens
from radial.stream_scroll import Address, WIDTH
from radial.continuous_page import Selection

g = Glyph(1, 1, b"\x00\x00\x00\xff")
u = Glyph(1, 1, b"\x00\x00\x01\xff")


class Reader:
    def __init__(self, where=1.0):
        self.calls = []
        self.where = where

    def select(self, q, cells, mode):
        assert mode == "aligned" and len(q) <= CUE
        self.calls.append((q, cells))
        a = Address(int((len(cells) - WIDTH) * self.where), WIDTH)
        return Selection(a.cells(cells), a.pack(), a.left, 1.0)


class Copy:
    def write(self, q, p, **options):
        assert len(q) + (4 if p is None else len(p) + 6) <= 4096
        assert q == q.strip_labels() and (p is None or p == p.strip_labels())
        self.seen = q, p
        fields = [("question", q)]
        if p is not None:
            fields.append(("source", p))
        positions = [(name, i, v.cells[i]) for name, v in fields for i in (0, len(v) // 2, len(v) - 1)]
        return Reply(
            Folio(tuple(item[-1] for item in positions)),
            Lens((None,) * len(positions)),
            "eos",
            tuple(dict(action="lift", field=name, position=i) for name, i, _ in positions),
            trace={"events": "native"},
        )


@pytest.mark.parametrize(
    "n,m,passes",
    [
        (4092, 0, 0),
        (4093, 0, 1),
        (1, 4089, 0),
        (1, 4090, 1),
        (3995, 96, 1),
        (3994, 97, 1),
        (10000, 10000, 2),
        (750, 4876, 1),
        (4000, 3000, 2),
    ],
)
def test_budget(n, m, passes):
    reader = Reader(0.5)
    model = PageWriter(reader=reader, pen=Copy())
    q = Folio((u,) * (n - 1) + (g,))
    p = Folio((g,) * (m - 1) + (u,)) if m else None
    answer = model.write(q, p)
    assert len(reader.calls) == passes
    for o, x in zip(answer.origin, answer.visual.cells, strict=True):
        assert (q if o["field"] == "question" else p).cells[o["position"]] == x
    assert answer.trace["events"] == "native"
    if not passes:
        assert "focus" not in answer.trace
        return
    t = answer.trace["focus"]
    assert t["origin_coordinates"] == "original"
    for k, doc, part in zip(("question", "source"), (q, p), model.pen.seen):
        if doc is None:
            continue
        assert len(doc) == t["original"][k]["size"]
        assert doc.fingerprint == t["original"][k]["visual"]
        ids = [i for a, b in t["ranges"][k] for i in range(a, b)]
        assert ids == sorted(set(ids))
        assert tuple(doc.cells[i] for i in ids) == part.cells
        for o in (o for o in answer.origin if o["field"] == k):
            assert o["position"] in ids
        if k in t["search"]:
            x, y = t["search"][k]["selected"]
            assert set(range(x, y)).issubset(ids)


def test_detached():
    reader = Reader()
    model = PageWriter(reader=reader, pen=Copy())
    tape = model.stream("甲" * 4110 + "乙")
    r = model.write("水", tape)
    assert r.origin[-1]["position"] == 4110 and r.projection.cells[-1] == "乙"
    for x in (model.write("水", tape.blind()), model.write("水", tape, project=False)):
        assert x.visual == r.visual and x.origin == r.origin and x.trace == r.trace
        assert x.projection.cells[-1] is None
    edited = tape.replace(4110, u)
    changed = model.page(edited).write("水")
    assert changed.visual.cells[-1] == u and changed.projection.cells[-1] is None


def test_many_parts_exceed_single_folio():
    reader = Reader()
    model = PageWriter(reader=reader, pen=Copy())
    ten = Folio((g,) * 9999 + (u,))
    page = model.page(ten, ten, ten)
    assert len(page.tape) == 30000
    answer = page.write(Folio((g,)))
    assert answer.origin[-1]["position"] == 29999
    assert answer.visual.cells[-1] == u
    assert len(reader.calls[0][1]) == 30000


def test_reject_bad_provenance():
    class BadReader(Reader):
        def select(self, *a, **k):
            return replace(super().select(*a, **k), left=0)

    class BadCopy(Copy):
        def write(self, *a, **k):
            r = super().write(*a, **k)
            return replace(r, visual=Folio((u,) * len(r.visual)))

    for reader, pen in ((BadReader(), Copy()), (Reader(), BadCopy())):
        model = PageWriter(reader=reader, pen=pen)
        with pytest.raises(ValueError):
            model.write(Folio((u,)), Folio((g,) * 4096))
