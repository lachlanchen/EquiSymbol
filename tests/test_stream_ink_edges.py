"""Compare every trained-rule candidate to a scalar scan at pixel boundaries."""

import numpy as np
import pytest

from radial.stream_ink_edges import RULES, PADS, pixels, refit, sweep


def one(dark, box, rule, i):
    start, end = box[1 - i % 2], box[3 - i % 2]
    field = dark.T if i % 2 == 0 else dark
    center = (box[i % 2] + box[2 + i % 2]) // 2
    lo, hi = (0, center) if i < 2 else (center + 1, len(field))
    edge = box[i] + (1 if i >= 2 else -1) * pixels(rule[i % 2], len(dark))
    pivot = max(lo, min(hi, edge))
    radius, weight = pixels(rule[2], len(dark)), rule[3]

    def value(k):
        n = 0
        for x in range(start, end):
            a = k > 0 and field[k - 1, x]
            b = k < len(field) and field[k, x]
            n += int(a or b) + 2 * int(a and b)
        return (k - pivot) ** 2 * (end - start) + n * weight * radius**2, abs(pivot - k), k

    return min(range(max(lo, pivot - radius), min(hi, pivot + radius) + 1), key=value)


def test_scalar():
    rng = np.random.default_rng(8591)
    data = rng.random((211, 145)) < 0.35
    for box in [(0, 0, 145, 211), (21, 20, 76, 23), (14, 7, 15, 8), (141, 204, 145, 211)]:
        outputs = sweep(data, box)
        for rule, result in zip(PADS + RULES, outputs, strict=True):
            assert result == tuple(one(data, box, rule, i) for i in range(4))


def test_move():
    sheet = np.full((1024, 300), 255, dtype=np.uint8)
    sheet[16:50, 35:226] = 0
    assert refit(sheet, (10, 10, 250, 48), (0, 0, 8, 1)) == (10, 10, 250, 51)
    assert refit(sheet, (10, 10, 250, 48), (0, 0, 0, 0)) == (10, 10, 250, 48)
    with pytest.raises(ValueError):
        refit(sheet, (10, 10, 250, 48), (0, 0, 9, 1))
    with pytest.raises(ValueError):
        refit(sheet, (10, 10, 310, 48), (0, 0, 8, 1))


def test_attribution_and_whitespace():
    from research.grade_stream_ink_edges import observe, old, PADS

    d = np.zeros((1024, 101), bool)
    d[10:42, 20:80] = True
    ref = [(20, 10, 80, 42)]
    left = [0.05, 0.6, 0.15, 0.75]
    top = dict(box=[20, 10, 80, 40], proposal=dict(word=[0.05, 0.60, 0.15, 0.75]))
    ans = observe(
        ({"row": 0}, top, left, ref, d, old.integral(d)), [PADS[0], (0, 2, 0, 0), (0, 0, 8, 1)]
    )
    assert ans[0]["strict"] and not ans[0]["intact"] and ans[0]["cuts"] == 60
    assert ans[1]["intact"] and ans[2]["intact"] and ans[2]["cuts"] == 0
    assert not observe(({"row": 0}, top, [0.1, 0.1, 0.2, 0.2], ref, d, old.integral(d)), PADS)[1][
        "intact"
    ]
    assert observe(({"row": 0}, None, None, ref, d, None), [PADS[0]])[0]["box"] is None


def test_calibration_order():
    from research.grade_stream_ink_edges import GRID, choose

    scores = np.zeros((len(GRID), 3), np.int64)
    assert choose(scores)["selected"] == [0, 0, len(PADS)]
    scores[8, 1] = 1
    scores[15, 0] = 1
    scores[37:39, 0] = 1
    scores[37, 2] = 2
    assert choose(scores)["selected"] == [0, 15, 38]


def test_bootstrap_whole_pages():
    from research.grade_stream_ink_edges import intervals, BOOKS, NAMES

    rows = []
    for b in BOOKS:
        for i in range(5):
            for page in range(2):
                for _ in range(page + 1):
                    rows.append(
                        dict(
                            book=b,
                            page=page,
                            fold=i,
                            arms={
                                k: {"intact": int(k == "adaptive" and page), "strict": 1} for k in NAMES
                            },
                        )
                    )
    ci = intervals(rows)
    assert ci["both"]["intact_vs_raw"]["gain"] == 2 / 3
    assert ci["both"]["strict_vs_raw"]["limits"] == [0, 0]
    assert all(
        ci[b]["intact_vs_padding"]["limits"][0] < 2 / 3 < ci[b]["intact_vs_padding"]["limits"][1]
        for b in BOOKS
    )


def test_replay_on_borders_and_scattered_ink():
    from research.audit_stream_ink_edges import solve, inspect, CANDIDATES
    from research.grade_stream_ink_edges import GRID, observe, old

    rng = np.random.default_rng(785)
    assert CANDIDATES == GRID
    for h, w in [(1, 1), (120, 206), (2650, 1600)]:
        plane = rng.random((h, w)) < 0.16
        for box in [(0, 0, w, h), (w // 3, h // 3, w // 3 + 1, h // 3 + 1), (w // 4, h // 4, w, h)]:
            pairs = solve(plane, box, CANDIDATES)
            assert pairs == sweep(plane, box)
            left = [0.08, 0.15, 0.18, 0.22]
            ref = [dict(left=left, right=[0, 0, 1, 1])]
            prop = dict(word=left)
            v = observe(
                (
                    {"row": 0},
                    {"box": list(box), "proposal": prop},
                    left,
                    [(0, 0, w, h)],
                    plane,
                    old.integral(plane),
                ),
                GRID,
            )
            unique = {r: inspect(plane, ref, 0, prop, r) for r in set(pairs)}
            assert [unique[r] for r in pairs] == v
