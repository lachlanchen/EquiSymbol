"""Exercise the real transport, marks, transition and server. Synthetic score arrays."""

from pathlib import Path
from types import SimpleNamespace as N
from threading import RLock

import numpy as np
import pytest

from equisymbol import glyphs as api, visual_memory as transfer, turn_reader as m
from equisymbol.day import workbook as w
from equisymbol.day.desk import BadInput
from radial.stream_folio import Folio, Glyph


def sign(i):
    return Glyph(9, 10, bytes((i % 229, 120, 17, 255)) * 90)


def strip(n):
    return Folio(tuple(sign(i) for i in range(n)))


class Sheet:
    def __init__(self, paper):
        self.n = len(paper)
        self.source = m.ws._Fixed(paper, paper)

    def observe(self, q):
        table = m.ws.m.windows(self.n, len(q))
        self_view = N(original=self.source)
        return N(
            original=self.source,
            question=q,
            windows=table,
            quote=lambda i, j, p: m.ws.Page.quote(self_view, i, j, p),
            fields=lambda: ((v, (len(q),)) for v in table),
        )


def read(window, n):
    z = np.zeros((window.stop - window.first, 4))
    # The second query moves the next focus if a previous question is visible.
    location = 125 if n > 1 else 23
    z[location, 0] = 21
    z[:, 1:3] = -9
    z[[23, 125], 1:3] = np.array([[5.1, 5.1], [5.0, 5.0]])
    head = np.zeros(m.EXTRAS)
    head[1 : 1 + m.law.WORDS] = -10.0
    head[1 + m.law.WORDS + m.law.BREAKS.index(0) + 1] = 5
    return head, z


class TestReader:
    __test__ = False
    mode = "motion"
    lock = RLock()
    gap = strip(1)
    system = N(
        attention=N(read=read), model=N(prepare=lambda v: N(working=N(visual=v)))
    )

    def open(self, v):
        return m.Sequence(self, Sheet(v), "live")


@pytest.fixture
def browser(monkeypatch):
    monkeypatch.setitem(
        w.READERS,
        "english",
        dict(pin=w.RELEASES["english"], previous=True, compact=True, bookmark=True),
    )
    monkeypatch.setattr(w, "restore", lambda _: TestReader())
    return api.Reader("english")


def test_visual_context_survives_a_new_session(browser, tmp_path):
    p = strip(182)
    q = strip(1)
    first = browser.ask(p, q)
    assert first.record["memory"]["route"] == "first"
    second = browser.ask(p, q, previous=first)
    path = second.save(tmp_path / "two")
    assert set(["memory.eqm", "focus.png", "context.eqg"]).issubset(
        v.name for v in path.iterdir()
    )
    b = api.Reader("english")
    resumed = b.ask(p, q, previous=path / "memory.eqm")
    replay = b.ask(p, q, previous=path / "question.eqg")
    assert replay.record["memory"]["route"] == "replayed"
    assert resumed.record["memory"]["route"] == "certified"
    assert replay.answer.eqg != resumed.answer.eqg
    assert resumed.record["memory"]["changed_choice"]
    w.READERS["english"]["compact"] = False
    exact = api.Reader("english").ask(p, q, previous=second)
    assert exact.answer.eqg == resumed.answer.eqg
    assert (
        exact.record["memory"]["route"] == "recovered"
        and exact.record["bookmark"] == resumed.record["bookmark"]
    )
    with pytest.raises(BadInput):
        b.ask(strip(181), q, previous=path / "memory.eqm")
    with pytest.raises(BadInput):
        b.ask(p, q, previous=path / "focus.png")
    with pytest.raises(BadInput):
        b.ask(q, p, previous=path / "memory.eqm")


def test_bookmark_integrity(browser, tmp_path):
    p = strip(159)
    a = browser.ask(p, strip(1))
    raw = a.record["bookmark"]
    assert transfer.source({"kind": "ids", "data": "[5,2]"}) == transfer.source(
        {"kind": "ids", "data": "[5, 2]"}
    )
    for key, val in (
        ("focus", "ABCD"),
        ("reader", "other"),
        ("query", raw["focus"]),
        ("last", 5),
    ):
        x = tmp_path / "bad.eqm"
        x.write_bytes(transfer.bytes_of({**raw, key: val}))
        with pytest.raises(BadInput):
            browser.ask(p, strip(1), previous=Path(x))
    with pytest.raises(ValueError):
        transfer.load_bytes(b'{"format":"x","format":"y"}')


def test_uncertain_selection_recovers(monkeypatch, browser):
    from equisymbol.focus_strip import Test

    p = strip(181)
    a = browser.ask(p, strip(2))
    monkeypatch.setattr(transfer, "_test", lambda *_: Test(False, -0.2, 0.0, None))
    b = browser.ask(p, strip(1), previous=a)
    assert b.record["memory"]["route"] == "recovered"
    assert b.record["memory"]["clearance"] == -0.2
    assert b.record["locations"][0]["start"] == 125
