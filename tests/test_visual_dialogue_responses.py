from io import BytesIO
from zipfile import ZipFile

import pytest
import numpy as np

from research.visual_dialogue import responses as r
from equisymbol.visual_dialogue.surface import Surface, SIZE


def test_raw_marks():
    deck = BytesIO()
    data = []
    seen = set()
    ink = Surface()
    x = np.zeros(SIZE, dtype=np.float32)
    with ZipFile(deck, "w") as out:
        for j in (*ink.index.joint.alphabet.encode("看見 dreams 𘯇 !"), 151645):
            x.fill(0)
            x[j] = 2
            ink.step(x)
            a = ink.finish()
            rec = r.archive(out, seen, a)
            rec["limit"] = len(ink.path)
            data.append(rec)
    assert data[-1]["marks"] != data[-1]["packet"] and any(
        rec["record"]["text"] is None for rec in data
    )
    replayed = set()
    with ZipFile(deck, "r") as z:
        for rec in data:
            answer = r.replay(z, rec, replayed)
            assert answer.record() == rec["record"]
        assert replayed == seen
        rec["record"]["stop"] = "cap"
        with pytest.raises(ValueError):
            r.replay(z, rec, set())


def test_assembly():
    data = []
    for i in range(19):
        task = ("book", "wmt22", "science", "reading")[i % 4]
        allowed = (
            ("photograph", "replacement", "typed")
            if task in ("wmt22", "reading")
            else ("photograph", "replacement")
        )
        data.append(
            dict(
                row=i,
                task=task,
                variants={k: {"ids": [0] * (30 + i * 87)} for k in allowed},
            )
        )
    groups = r.plan(data)
    assert len(r.order(groups)) == 64
    assert r.order(groups) == r.order(r.plan(data))
    assert len({(x.i, x.key) for g in groups for x in g}) == sum(
        len(a["variants"]) for a in data
    )
    assert all(
        len(g) * max(x.n for x in g) <= 4096
        and len({x.limit for x in g}) == 1
        and len(g) <= 8
        for g in groups
    )


def test_page_source_order():
    source = dict(
        id="a",
        task="reading",
        page_rgb="a",
        replacement="b",
        question_rgb="c",
        question="d",
    )
    variants = {
        view: dict(ids=[1], planes=[{"rgb": v} for v in order])
        for view, order in (("replacement", "bc"), ("photograph", "ac"), ("typed", "a"))
    }
    turn = dict(id="a", task="reading", row=0, variants=variants)
    calls = r.plan([turn])[0]
    assert [r.bind_row(source, turn, x, 0)["page"] for x in calls] == ["a", "b", "a"]
    variants["replacement"]["planes"].reverse()
    with pytest.raises(AssertionError):
        r.bind_row(source, turn, calls[1], 0)


def test_guard(monkeypatch):
    from research.visual_dialogue import capture

    monkeypatch.setattr(capture.c, "start", lambda: None)
    with pytest.raises(ValueError):
        capture.seal("panel", "answers", "predict", "a", "b")
    with pytest.raises(ValueError):
        capture.identify("missing")
