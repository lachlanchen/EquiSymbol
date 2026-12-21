from types import SimpleNamespace

import pytest
from research.surprising_ink import transfer as t
from radial.stream_folio import png


def test_only_photograph():
    im = t.ink.snapshot("打印文字。")
    raw = png(im)
    source = dict(rgb=t.ink.visual_hash(im), png=t.c.digest(raw))
    assert t.picture(raw, source).tobytes() == im.tobytes()
    with pytest.raises(ValueError):
        t.picture(raw, source | {"rgb": "0" * 64})


def test_vote_fallback_keeps_both_points(monkeypatch):
    im = t.ink.snapshot("This question uses different widths.")
    line = t.q.Line(0.0, ())
    pointer = t.v.subject.Point(None, None, None, None)
    eye = SimpleNamespace(read=lambda photo: line)
    actors = {k: SimpleNamespace(read=lambda photo: pointer) for k in t.q.POINTS}

    def forbidden(*args):
        raise AssertionError("No context should be used")

    monkeypatch.setattr(t.q, "choose", forbidden)
    votes, locations, out, marks, _ = t.nominate(im, eye, actors, None, forbidden)
    assert set(votes) == set(t.METHODS)
    assert len(locations) == 2 and not out["accepts"] and marks is None
    assert all(votes[k] == votes["change"] for k in t.q.METHODS)
