import numpy as np
import pytest
from PIL import Image, ImageDraw
from types import SimpleNamespace as NS
from radial.stream_folio import Folio, Glyph
from equisymbol import (
    article,
    line_alphabet as a,
    line_capture as lc,
    printed_paper as pg,
)


def path(text):
    d = a.codes()
    return np.array(
        [0, 0] + [z for v in text for z in (d.get(v, 96), d.get(v, 96), 0)] + [0],
        dtype=np.uint8,
    )


def example():
    gray = np.full((60, 120), 255, np.uint8)
    gray[3:19, 0:70] = 100
    gray[26:44, 1:82] = 90
    return Image.fromarray(gray)


def lines(words):
    source = example()
    ink = lc.prepare(source)
    items = [
        lc.align(path(v), r, 12 * len(v), ink)
        for r, v in zip(lc.intervals(source), words, strict=True)
    ]
    return lc.merge(source, ink, items)


def test_reading():
    view = lines(["eye", "see"])
    print_space = view.cuts[:, 5].nonzero()[0].tolist()
    assert print_space == [3] and view.cuts[3, 4] == 0
    assert view.original.crop(view.cuts[3, :4].tolist()).getpixel((0, 0)) == 255
    assert view.visual == article.visual.paint("eye see")
    assert lines(["un-", "broken"]).visual == article.visual.paint("unbroken")
    assert lines(["x-", "Y"]).visual == article.visual.paint("x- Y")
    assert lines(["4-", "m"]).visual == article.visual.paint("4- m")


def test_real_cells():
    rec = lines(["ZÄo", "1"])
    assert rec.visual.cells[1] == Glyph.from_image(
        rec.original.crop(rec.cuts[1, :4].tolist())
    )
    assert rec.cuts[1, 4] == -1
    assert rec.visual == rec.visual.strip_labels()
    assert all(x.text is None and x.suggested is None for x in rec.visual.cells)
    assert tuple(int(k) for k in rec.cuts[:, 4])[-2] == 0


def test_monotonic():
    rng = np.random.default_rng(70)
    for w in (10, 17, 32, 141, 386):
        for n in range(1, 11):
            rect = (2, 1, 2 + w, 20)
            ink = rng.integers(0, 256, (24, w + 4), dtype=np.uint8)
            strip, f = a.fit_ink(ink[1:20, 2 : w + 2])
            row = lc.align(path("x" * n), rect, f, ink)
            assert len(row) == n and row[0][0] == 2 and row[-1][2] == 2 + w
            assert all(a0 < b0 for a0, _, b0, *_ in row)
            assert all(x[2] == y[0] for x, y in zip(row, row[1:]))
            assert len(set(r[4] for r in row)) == 1
    with pytest.raises(ValueError):
        lc.align(path("iii"), (0, 0, 2, 2), 1, ink)


def test_empty_or_broken():
    blank = Image.new("L", (200, 100), 255)
    cam = lc.Camera(None, "cpu", "fixture")
    cam._paths = lambda jobs: [np.zeros(192, dtype=np.uint8) for _ in jobs]
    views = list(cam.read([blank, example()]))
    assert len(views) == 2 and all(w.reading is None and w.reason for w in views)
    assert len(views[1].lines) == 2 and all(not row for _, row in views[1].lines)
    with pytest.raises(ValueError):
        lc.align(np.array([97]), (0, 0, 2, 2), 1, np.zeros((2, 2), np.uint8))


def test_choices_are_determined_by_pixels():
    view = example()
    ImageDraw.Draw(view).line((90, 12, 100, 12), fill=120)
    rows = lc.intervals(view)
    address = NS(column=1)
    assert len(rows) == 2 and not lc.diagnostic(address, rows, 0)
    assert lc.diagnostic(address, [(0, 5, 420, 27)], 0)
    assert not lc.diagnostic(NS(column=0), [(0, 5, 420, 27)], 0)
    assert not lc.diagnostic(address, [(0, 5, 420, 27), (0, 27, 420, 44)], 0)


def test_quotation_comes_from_observation():
    from equisymbol.turn_reader import Answer, Step

    field = lines(["CO", "LL"])
    q = article.capture("Where?")

    def open_field(source):
        assert source == field.visual

        def ask(question):
            assert question == q.visual
            quote = Folio(source.cells[1:4])
            reply = Answer(quote, quote, None, 1, 4, None, 0.8, 0.2)
            return Step(
                reply, len(question), len(question), 1, False, None, None, (), None
            )

        return NS(ask=ask)

    paper = NS(
        index=NS(sources=[field]),
        addresses=[NS(field=0)],
        engine=NS(camera=NS(open=open_field)),
    )
    search = pg.Search(paper, q, (NS(location=0, field=0),), "match")
    result = search.ask().output
    assert result.boxes == field.cuts[1:4, :4].tolist()
    assert result.visible == article.visual.paint("O L")
    assert result.source == Folio(
        tuple(Glyph.from_image(field.original.crop(x)) for x in result.boxes)
    )
    assert result.source != result.visible
    for v in (0, True, 2, None):
        with pytest.raises(ValueError):
            search.ask(v)
