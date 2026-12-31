"""Compare the pruning bound with every possible interval."""

import numpy as np
from research.visual_desk.nhc_score import align
from research.visual_desk.nhc_reach import intervals, assess


def line(xs):
    return [[10 * x, 0, 10 * x + 6, 6] for x in xs]


def brute(chars, boxes, truth, width):
    for a in range(len(chars)):
        for b in range(a + 1, min(a + width, len(chars)) + 1):
            pts = [
                ((x + r) / 2, (y + h) / 2)
                for ch, (x, y, r, h) in zip(chars[a:b], boxes[a:b], strict=True)
                if ch is None or not ch.isspace()
            ]
            n = len(align(pts, truth))
            if n and 5 * n >= 4 * max(len(pts), len(truth)):
                yield a, b


def test_no_missing_locations():
    rng = np.random.default_rng(87)
    for _ in range(200):
        n = int(rng.integers(1, 13))
        chars = [["a", "a", " ", None][i] for i in rng.integers(0, 4, n)]
        boxes = line(rng.integers(0, 8, n))
        truth = line(rng.integers(0, 8, int(rng.integers(1, 8))))
        limit = int(rng.integers(1, 13))
        result = list(intervals(chars, boxes, truth, limit))
        assert sorted(result) == list(brute(chars, boxes, truth, limit))


def test_spelling_at_wrong_address_and_unknown():
    boxes = line(range(6))
    reference = dict(text="to", boxes=boxes[4:])
    for z in ["Te", ["t", None]]:
        row = assess(["t", "o", " ", " ", *z], boxes, reference)
        assert row["near"] and not row["match"]
    assert assess(list("to  To"), boxes, reference)["match"] > 0
    assert assess(list("to  To"), boxes, reference, 1)["near"] == 0


def test_threshold_equality_and_collision():
    truth = line(range(5))
    a = list("wordx")
    v = list(intervals(a, line([0, 1, 2, 3, 3]), truth, 5))
    assert (0, 4) in v and (0, 5) in v
    assert not list(intervals(a, line([0, 1, 2, 2, 2]), truth, 5))
