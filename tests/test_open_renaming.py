"""Deterministic changes of spelling commute with the input and copy laws."""

import pytest
import torch
from equisymbol.open_quote.pages import Book, register
from equisymbol.ink_translation.addresses import pixels
from equisymbol.open_quote.pen import Pen
from equisymbol.paired_stream import PairedStrip
from research.open_quote import rename, emit
from test_open_quote import packet, mark, models, Known


def test_signs():
    base = Known()
    shapes = [mark(i) for i in range(2, 130)]
    marks = rename.drawings(shapes, base.ink.inverse)
    assert len({pixels(k) for k in marks.values()}) == 128
    with pytest.raises(ValueError):
        rename.drawings(shapes, set(map(pixels, marks.values())))
    with pytest.raises(ValueError):
        rename.drawings(shapes + [mark(140)])
    with pytest.raises(ValueError):
        rename.drawings([mark(8), mark(8)])
    a, b = shapes[:2]
    left = packet([a, b, b, mark(1)], [mark(10), mark(9), mark(8), mark(7)])
    right = packet([b, a])
    p = rename.change(left, marks)
    q = rename.change(right, marks)
    x = PairedStrip.loads(p)
    assert x.original.cells[-1] == mark(7) and x.reading.cells[-1] == mark(1)
    assert (
        x.original.cells[1]
        == x.reading.cells[1]
        == x.reading.cells[2]
        == marks[pixels(b)]
    )
    assert register(base, p, q)[1:] == register(base, left, right)[1:]


def test_pen():
    base = Known()
    body, table = models()
    with torch.no_grad():
        table.bias.fill_(200)
        writer = Pen(Book(base), body, table)
        p = packet([mark(8), mark(9), mark(8)])
        q = packet([mark(9)])
        site = writer.see(p, q)
        alt, keys, _ = rename.replace(site, q, base.ink.inverse)
        # Use the same batch position on both passes, as in the real replay.
        before = writer.batch([site, site])[0]
        after = writer.batch([alt, site])[0]
        assert before["register"]["returned"] == after["register"]["returned"] > 0
        for k in ("packet", "quote"):
            assert after[k] == rename.change(before[k], keys) != before[k]
        assert before["interval"] == after["interval"]
        assert before["decisions"] == after["decisions"]


def test_group():
    rows = [
        dict(
            positions=width,
            fixed=width - 1,
            active=int(i % 2 == 0),
            missing=None,
            available=True,
        )
        for i, width in enumerate([100, 400, 1100, 1000, 1024, 1020, 2000, 500])
    ]
    rows[4]["missing"] = "width"
    rows[5]["available"] = False
    assert list(emit.batches(rows)) == [[0, 2], [6]]
    assert sorted(i for g in emit.batches(rows, True) for i in g) == [
        0,
        1,
        2,
        3,
        4,
        6,
        7,
    ]
