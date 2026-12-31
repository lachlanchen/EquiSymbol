from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pytest
import torch
from equisymbol import numerical_vision as m, paragraph_reader as p, number_places as g
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio
from research.paragraph_arithmetic import panel, emit, course


def test_projection_is_global():
    f = 2109
    spans = [
        g.Place(i, i + 2, (i + 3) * g.SCALE) for i in (0, 161, 810, 901, 1000, 2013)
    ]
    assert p.attachment(f, 31, spans) == course.address(f, 31, spans)
    with pytest.raises(ArithmeticError):
        p.attachment(f, 31, [g.Place(f - 1, f + 2, 3)])


def test_glyph_first_pen():
    joint = lexicon()
    writer = p.Pen(joint.alphabet)
    for value in (1, -125690, 1000000, 0, 123456789000000, 11 * g.SCALE + 10):
        ink = writer.number(value)
        encoded = Carrier.make(joint, ink)
        assert "".join(encoded.characters) == g.decimal(value)
        assert encoded.ink == ink
        assert p.content(list(encoded.addresses)) == g.decimal(value)
        recycled = Carrier.receive(joint, p.content(encoded))
        assert recycled.ink == ink


def test_original_and_displaced_views_are_distinct():
    rows = [dict(key=k, index=i) for k in ("B", "A", "C") for i in (0, 1, 2)]
    group = list(panel.selection(rows, size=3))
    assert sorted(a for a, _ in group) == [0, 1, 3, 4, 6, 7]
    assert len({b for _, b in group}) == 3
    for i, j in group:
        assert rows[i]["key"] != rows[j]["key"] and rows[j]["index"] == 0


def reading():
    torch.set_num_threads(1)
    page = torch.tensor([[0]])
    view = torch.full((1, g.MAXIMUM), -1)
    view[:, :2] = 0
    args = m.Scene(page, view, None, None, None, None)

    def active(size, i=0):
        z = torch.full((1, size), m.MASK)
        z[0, i] = 0
        return z

    # Two physical operands with one answer, 17+37.
    k = torch.tensor([[0.15, 0.05, 0.05, 0.0, 0.6, 0.15]])
    law = m.Reading(
        k.log(),
        active(1),
        active(18 * m.INTERVAL, 2 * m.INTERVAL),
        active(g.LITERALS, 2),
        active(g.MAXIMUM),
        active(g.MAXIMUM),
        active(g.MAXIMUM**2, 1),
        active(g.MAXIMUM**2, 1),
    )
    (row,) = p.forecasts(law, args)
    return p.distribution(2, 16, row)


def test_archive_replays_source_operands():
    joint = lexicon()
    page = "17 books and 37."
    points = list(g.scan(g.spelling(page)))
    pred = reading()
    img = BytesIO()
    with ZipFile(img, "w") as fd:
        r = emit.outcomes(
            "typed",
            emit.Sheet(page, joint.alphabet),
            points,
            pred,
            p.Pen(joint.alphabet),
            panel.Images(fd),
            {},
        )
    answer = r["answers"]["ordinary"]
    assert answer["operation"] == "sum"
    assert answer["output"]["text"] == "54"
    assert r["answers"]["masked"]["operation"] == "quote"
    assert [x["read"]["text"] for x in answer["operands"]] == ["17", "37"]
    from research.paragraph_arithmetic import seal

    with ZipFile(img) as fd:
        seal.verify(r, seal.Pictures(fd), page)
        raw = answer["output"]
        assert np.frombuffer(fd.read(r["weights"]), "<f8").sum() == pytest.approx(0.85)
        assert (
            Carrier.receive(joint, fd.read(raw["packet"])).ink
            == Folio.read(fd.read(raw["png"])).strip_labels()
        )
