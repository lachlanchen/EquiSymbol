"""Longer decoder checks with actual paired draws and adversarial replays."""

from types import SimpleNamespace
from copy import deepcopy

import pytest
from research.glyph_law.length import emit, score, recount


class Strip(SimpleNamespace):
    def __len__(self):
        return len(self.cells)


def path(events, stop="limit"):
    return SimpleNamespace(
        decisions=SimpleNamespace(events=tuple(events)),
        stop=stop,
        cells=Strip(cells=tuple(events)),
    )


def test_prefix():
    a = path("AB")

    def ok(u, v):
        return score.consistent(u, v, 2, 4)

    assert ok(a, path("ABC", "eos"))
    assert ok(a, path("ABCD"))
    assert ok(path("AB", "eos"), path("AB", "eos"))
    assert not ok(path("AB", "eos"), path("ABC", "eos"))
    assert not ok(a, path("ABC"))
    assert not ok(a, path("DBCD"))
    assert not ok(a, path("A"))
    with pytest.raises(ValueError):
        ok(a, path("ABCDX"))


def test_recount():
    cases = []
    for j, c in enumerate(("opus", "flores")):
        for i in range(8):
            for h, lang in enumerate(("en", "zh")):
                d = (1 + j + h + i % 4) * 0.014
                y = {}
                for a in emit.ARMS:
                    for tail in ("", "_guard", "_inverse", "_before"):
                        p = d + (0.03 if a in ("dense", "shared") else 0)
                        if tail == "_before":
                            p = 0.0
                        y[a + tail] = dict(
                            grades=dict(ended_chrf=p, ended_wrong=0.01, ended=1), events={}
                        )
                cases.append(dict(corpus=c, direction=lang, key=i, outputs=y))
    doc = score.estimates(cases, trials=100, n=8)
    verdict = score.decision(doc)
    assert verdict["passed"] and verdict["visual_passed"]
    rec = recount.intervals(cases, doc["estimates"], 8126005, trials=100, n=8)
    assert rec["intervals"] == 110 and rec["max_drift"] < 1e-12
    wrong = deepcopy(doc["estimates"])
    wrong["macro"]["differences"]["shared_minus_dense"]["hi"] += 0.1
    with pytest.raises(AssertionError):
        recount.intervals(cases, wrong, 8126005, trials=100, n=8)
