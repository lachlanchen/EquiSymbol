"""Raw pixels and readable copies are distinct endpoints."""

from collections import Counter, defaultdict
from io import BytesIO
from zipfile import ZipFile

import pytest
import torch
from equisymbol.answer_runs.tape import Tape
from equisymbol.open_quote.pages import Book
from equisymbol.open_quote.pen import Pen
from research.open_quote import reopen, panel
from research.open_quote.study import c
from test_open_quote import packet, mark, Known, models


class ExampleTape(Known, Tape):
    pass


def test_readback():
    book = Book(ExampleTape())
    p = packet([mark(2), mark(5), mark(2)], [mark(9), mark(10), mark(8)])
    q = packet([mark(5), mark(2), mark(1)])
    record = panel.describe(book, p, q)
    assert record["active"] == 2
    record.update(p=c.digest(p), q=c.digest(q))
    view, sample, _ = reopen.metadata(record, book, p, q)
    assert sample.page == (4, 5, 4) and sample.question == (5, 4, 3)
    assert reopen.show(book.base, p) == "\ufffc" * 3
    assert view.ink.packet((4, 5, 4)) != p
    net, table = models()
    with torch.no_grad():
        table.bias.fill_(200)
        value = Pen(book, net, table).read(p, q)
    with ZipFile(BytesIO(), "w") as z, ZipFile(BytesIO(), "w") as a:
        z.writestr(record["p"] + ".eqr", p)
        z.writestr(record["q"] + ".eqr", q)
        for k in ("packet", "quote"):
            raw = value[k]
            value[k] = c.digest(raw)
            a.writestr(value[k] + ".eqr", raw)
        record.update(arms=dict(shared=value))
        out = reopen.validate(
            book, book.base, record, z, a, set(), defaultdict(Counter)
        )
        assert out["shared"]["local"] == out["shared"]["unread"] > 0
        value["register"]["returned"] += 1
        with pytest.raises(AssertionError):
            reopen.validate(book, book.base, record, z, a, set(), defaultdict(Counter))


def test_missing():
    result = reopen.complete(
        dict(panel="letters", active=0, missing="input"),
        {},
        None,
        reopen.reply(None, "input"),
    )
    assert all(v["error"] == "input" for v in result.values())
    assert len(result) == 5 and not any(v["glyphs"] for v in result.values())
    with pytest.raises(AssertionError):
        reopen.reply(None, None)
