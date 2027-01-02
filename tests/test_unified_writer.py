"""Each question stays attached to its own side when the page changes."""

from types import SimpleNamespace
from research.unified_ink.write import pairs, prepare
import pytest


def rows():
    for i in range(3):
        for mode in ("typed", "rows", "strokes"):
            for face in ("",) if mode == "typed" else ("A", "B"):
                fields = {
                    name: dict(packet=(mode, i, face, name))
                    for name in ("p", "q0", "q1")
                }
                yield dict(i=i, mode=mode, face=face, fields=fields)


def test_sources():
    x = list(rows())
    tasks = list(pairs(x))
    assert len(tasks) == 42 and sum(r["mode"] == "other" for r in tasks) == 12
    for r in tasks:
        assert (
            r["p"][0] == r["q"][0]
            and r["q"][-1] == "q" + str(r["ask"])
            and r["p"][-1] == "p"
        )
        assert r["p"][2] == r["q"][2] == r["face"]
        assert r["p"][1] == ((r["q"][1] + int(r["mode"] == "other")) % 3)
    for bad in (x[:-1], x + x[2:3]):
        with pytest.raises(ValueError):
            list(pairs(bad))


def test_need():
    def scan(p, q):
        return SimpleNamespace(blocked=lambda: dict(page=p, question=q))

    tables = (
        SimpleNamespace(inspect=scan),
        SimpleNamespace(inspect=lambda p, q: "new"),
    )
    assert prepare(tables, 0, 0)[0] == "base"
    assert prepare(tables, 0, 1) == ("wide", "new")
    assert prepare(tables, 1, 0) == ("wide", "new")
