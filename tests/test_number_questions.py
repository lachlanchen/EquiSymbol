"""No corpus or neural restore. Verify session ownership, scoring and controls."""

from threading import RLock
from types import SimpleNamespace as Box

import pytest

from equisymbol import number_session as n
from research.number_questions import score, serve, check


def test_books_do_not_alias_camera_or_question(monkeypatch):
    def init_page(sys, paper):
        return Box(system=sys, photo=False, observe=lambda x: (paper, x))

    monkeypatch.setattr(n.turn, "Page", init_page)
    monkeypatch.setattr(n.workbook, "observe_question", lambda eye, q: (q, None))
    monkeypatch.setattr(n.pr, "read_question", lambda eye, x: x)
    reader = Box(
        eye=Box(system=object(), lock=RLock()), inspect=lambda view: (view, [], None)
    )
    with n.Numbers(reader, "p") as a, n.Numbers(reader, "other") as b:
        assert a.inspect("one").result == ("p", "one")
        assert not a.extra_bytes
        assert b.inspect("two").result == ("other", "two")
        assert a.inspect("two").result == ("p", "two")
        a.reset()
        assert a.inspect("one").result == ("p", "one")
        b.close()
        assert a.inspect("again").result == ("p", "again")
        with pytest.raises(ValueError, match="closed"):
            b.inspect("stale")
    assert a._page is None and a._model is None
    with pytest.raises(ValueError):
        a.reset()


def test_camera_memory_is_per_page(monkeypatch):
    def init_page(sys, paper):
        return Box(system=sys, photo=True, data=(paper, None, [], object(), object()))

    monkeypatch.setattr(n.turn, "Page", init_page)
    monkeypatch.setattr(n.sheet, "_PageReader", Box(_moments=object()))
    sys = Box(
        device=Box(type="cpu"),
        keys=Box(dtype=n.torch.float32),
        contraction=n.sheet.sequential,
        _moments=Box(__func__=n.sheet._PageReader._moments),
    )
    model = Box(eye=Box(system=sys, lock=RLock()))
    with n.Numbers(model, "a") as a, n.Numbers(model, "b") as b:
        assert a._page.system._field.states is a._page.data[-1]
        assert b._page.system._field is not a._page.system._field
        assert not hasattr(model.eye.system, "_field")
        assert a.extra_bytes == 0
        with pytest.raises(ValueError, match="Different photograph"):
            a._page.system._moments(
                b._page.data[-1], b._page.data[-2], None, None, True
            )


def test_parity_compares_locations_and_packets():
    r = dict(action="difference", mass=0.7, locations=[3, 8], packet="a")
    assert serve.identical(r, {**r, "mass": 0.8}) == pytest.approx(0.1)
    with pytest.raises(AssertionError):
        serve.identical(r, {**r, "locations": [2, 8]})
    with pytest.raises(AssertionError):
        serve.identical(r, {**r, "packet": "b"})


def metric(x, y):
    def key(t):
        return t[0] if isinstance(t, (tuple, list)) else t

    return [float(key(x) == key(y))] * 2


def example(i, name, refs, reply, article=0):
    val = [(x,) for x in refs]
    out = dict(text=reply, action="read", **score.score(reply, val, metric))
    return dict(
        i=i,
        id=str(i),
        question=name,
        valid=val,
        article=article,
        base="a",
        type="number",
        absent=True,
        unseen=True,
        **{k: {mode: out for mode in score.s.RULES} for k in score.s.TYPES},
    )


def test_disjoint_alternatives_and_exchange():
    rows = [
        example(0, "x", ["1", "2"], "2"),
        example(1, "y", ["2"], "2"),
        example(2, "x", ["4"], "4"),
        example(3, "v", ["3"], "3"),
    ]
    # (0,1) shares 2, (0,2) shares the query.
    pairs, nset = score.blocks(rows, metric)
    assert nset == 1 and len(pairs) == 1
    z = pairs[0]
    assert (z["i"], z["j"]) == (0, 3)
    assert z["pictured"]["match"] == 2 and z["pictured"]["swapped"] == 0
    z = score.contrast(rows[0], example(5, "v", ["3"], "2"), metric)
    assert z["typed"]["both"] == 0 and z["typed"]["changed"] == 0
    assert z["typed"]["match"] == z["typed"]["swapped"] == 1
    assert not score.pair([rows[0], example(7, "z", [], None)], metric)


def test_grouped_resampling():
    rows = [
        example(j, "q", ["9"], "9" if j < 3 else None, int(j >= 3)) for j in range(5)
    ]
    a = score.interval(rows, lambda x: x["typed"]["ordinary"]["hit"])
    assert a == dict(change=0.6, lo=0.0, hi=1.0)
    assert check.boot(rows, lambda x: x["typed"]["ordinary"]["hit"], a) == 1
    assert score.interval([], lambda x: None) is None
    assert score.table(rows)["typed"]["em"] == 0.6
    assert score.pair_scores([])["typed"]["assignment"] is None
