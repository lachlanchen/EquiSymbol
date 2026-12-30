from itertools import combinations, product
from math import nextafter
import numpy as np
import pytest

from research.second_reader import policy as p
from research.second_reader.evaluate import compare


def test_rule():
    y = {"text": "abc", "stop": "complete"}

    def at(x):
        return p.redirect(y, {"probability": x})

    assert at(0.5) and at(0) and not at(nextafter(0.5, 1)) and not at(1)
    assert p.redirect({"text": None, "stop": "unavailable"}, None)
    for v in [float("nan"), float("inf"), -0.1, 1.01]:
        with pytest.raises(ValueError):
            at(v)
    for txt in ["", None, "  "]:
        assert p.redirect(dict(y, text=txt), {"probability": 0.987})


def record(i, m):
    def metrics(f, t):
        return dict(f1=f, ns=t, exact=int(f == 1), answered=1)

    return dict(
        review=bool(m),
        arms=dict(
            lines=metrics((i % 3) / 2, 1 + i), big=metrics((i % 4) / 3, 100 + i * 10)
        ),
        same={"big": False},
    )


def test_equal_time_and_equal_count_are_different():
    for mask in product(range(2), repeat=6):
        rows = [record(i, j) for i, j in enumerate(mask)]
        counts = p.point(rows, "big")
        a, b, c, q = p.table(rows, "big")
        f, cost = [], []
        for k in combinations(range(6), sum(mask)):
            choose = np.zeros(6, dtype=bool)
            choose[list(k)] = True
            f.append(np.where(choose, b[:, 0], a[:, 0]).mean())
            cost.append(a[:, 3].sum() + b[choose, 3].sum())
        assert counts["upper"] == pytest.approx(max(f))
        assert counts["lower"] == pytest.approx(min(f))
        assert counts["lottery"]["count"]["f1"] == pytest.approx(np.mean(f))
        assert counts["lottery"]["count"]["ns"] == pytest.approx(np.mean(cost))
        assert counts["lottery"]["time"]["ns"] == pytest.approx(c[:, 3].sum())
        assert counts["agreement_lines"] == 6 - sum(mask)
        assert counts["agreement_companion"] == sum(mask)
        if mask == (1, 1, 1, 0, 0, 0):
            assert counts["lottery"]["time"]["rate"] < 0.5


def test_repeated_families_reweight_the_lottery():
    rows = []
    for g, n in zip(p.COLLECTIONS, (7, 5)):
        for i in range(n):
            for view in p.VIEWS:
                for slot in (0, 1):
                    tag = dict(
                        position=i, view=view, slot=slot, corpus=g, cluster=i // 2
                    )
                    r = record(i + slot, int((i + slot) % 3 == 0))
                    rows.append(dict(r, **tag, part="intact"))
                    if view == "phone" and not slot:
                        rows.append(dict(record(i + 1, 1), **tag, part="other"))
    weights = p.replicas(rows, n=45)
    result = p.summarize(rows, "big", weights)
    assert not result["checks"]["size"]
    assert result["totals"]["all"]["intact"]["n"] == 48
    brute = []
    for j in range(46):
        z = []
        for g, v in product(p.COLLECTIONS, p.VIEWS):
            ind, w = weights[g]
            sample = [
                r
                for r in rows
                if r["part"] == "intact" and r["corpus"] == g and r["view"] == v
                for _ in range(int(w[j, ind[r["cluster"]]]))
            ]
            fraction = sum(r["review"] for r in sample) / len(sample)
            z.append(
                np.mean(
                    [
                        (1 - fraction) * r["arms"]["lines"]["f1"]
                        + fraction * r["arms"]["big"]["f1"]
                        for r in sample
                    ]
                )
            )
        brute.append(np.mean(z))
    ci = result["estimates"]["metrics"]["count"]["f1"]
    assert ci["value"] == pytest.approx(brute[0])
    assert [ci["lo"], ci["hi"]] == pytest.approx(np.quantile(brute[1:], [0.025, 0.975]))


def test_a_recovered_run_can_only_differ_in_time_to_match():
    row = {"ref": "first", "reply": "x", "ns": 7, "trace": 1, "part": "intact"}
    assert compare([row], [dict(row, ns=17)])["same"] == 1
    assert compare([row], [dict(row, trace=7)])["same"] == 0
    assert compare([row], [dict(row, reply="y")])["reply"] == 0
    with pytest.raises(ValueError):
        compare([row], [])
