"""Offline fixtures. No protected page, reference response or model needed."""

import numpy as np
import pytest

from research.two_questions import check, grade, seal, reserve
from research.answer_transfer.printer import Position


def test_locations():
    layout = [
        Position(0, 0, np.array([[128, 64, 64]], dtype=np.uint8), (1, 0)),
        Position(3, 0, np.zeros((0, 0), np.uint8), (3, 0)),
        Position(4, 0, np.array([[10, 234, 20]], dtype=np.uint8), (4, 0)),
    ]
    size = (7, 1)
    positions = grade.geometry(size, layout)
    target = [[0, 1]]
    boxes = [[0, 0, 1, 1], [0, 0, 1, 1], [4, 0, 5, 1], [3, 0, 4, 1]]
    half, center = check.locate(boxes, size, layout)
    assert half == {0} and center == {2}
    a, b = positions(boxes)
    assert a == {0, 1} and b == {1, 2}
    record = dict(
        mode="history",
        face="serif",
        role="quote",
        available=True,
        failed=False,
        probability=0.4,
        previous=True,
        text="A ",
        evidence=boxes,
    )
    obs = grade.score(record, "A b", target, {0, 2}, positions)
    assert obs["spelling"] and obs["location"] and obs["joint"] and not obs["center"]
    record.update(role="learned", text="A")
    obs = grade.score(record, "A b", target, {0, 2}, positions)
    assert obs["spelling"] and not obs["joint"] and not obs["location"]


def test_same_spelling_two_occurrences():
    d = dict(
        mode="ids",
        face="digital",
        role="quote",
        available=True,
        failed=False,
        probability=0.9,
        previous=False,
        text="yes",
        span=[4, 7],
    )
    a = grade.score(d, "yes yes", [[0, 3]], None, None)
    assert a["spelling"] and not a["location"]
    d.update(span=[0, 3], text="Yes")
    b = grade.score(d, "yes yes", [[0, 3]], None, None)
    assert not b["spelling"] and b["location"]
    d.update(role="declined", text="yes", available=False)
    assert not grade.score(d, "yes yes", [[0, 3]], None, None)["spelling"]


def test_transfer():
    keys = "available role text span mark request original delivered original_png delivered_png".split()
    rows = [
        dict(mode=k, failed=False, **{q: None for q in keys}) for k in check.DIGITAL
    ]
    assert seal.transport(rows) == "same"
    rows[0]["mark"] = "other"
    assert seal.transport(rows) != "same"
    rows[0]["failed"] = True
    assert seal.transport(rows) == "missing"


def test_whole_articles_resampled():
    g = np.random.default_rng(73)
    bits = g.integers(0, 4, size=(256, 100))
    cells = []
    pages = [dict(key=name) for name in reserve.NAMES for _ in range(64)]
    for i, r in enumerate(bits):
        for ix, mode in enumerate(grade.KEYS):
            for iv, v in enumerate(
                ("digital",) if mode in check.DIGITAL else check.VIEWS
            ):
                for j in (0, 1):
                    x = r[ix * 8 + iv * 2 + j]
                    good = x > 0
                    fail = r[ix * 8 + 5 + j] == 0
                    record = dict(
                        network="prior" if mode in check.INHERITED else "bilingual",
                        mode=mode,
                        face=v,
                        i=i,
                        j=j,
                        spelling=bool(good and not fail),
                        location=False,
                        center=False,
                        joint=False,
                        available=bool(not fail),
                        role="quote" if not fail else "error",
                        failed=bool(fail),
                    )
                    if not fail:
                        record.update(
                            previous=mode == "history", p=[0.49, 0.5, 0.8, 0.95][x]
                        )
                    cells.append(record)
    results = grade.stats(cells, "bilingual", pages)
    assert check.recount(results, pages, cells, "bilingual") == 126
    results["tables"]["en"]["contrast"]["history"]["both"]["ci"][1] += 0.03
    with pytest.raises(AssertionError):
        check.recount(results, pages, cells, "bilingual")
