from research import grade_continuous_page as grade, time_continuous_page as speed
from itertools import product
import numpy as np


def test_categories_and_tape():
    gold = [(1, 4, "p")]

    def a(x, y, in_para=True):
        return grade.classify(dict(exact=(x, y) == (1, 4), hit=[x, y], paragraph=in_para), gold)

    assert a(2, 3) == "overlap" and a(1, 5) == "one_edge" and a(0, 1) == "separate"
    assert a(2, 4, False) == "other_paragraph" and a(1, 4) == "exact"
    views = []
    labels = []
    for i, condition in product(range(2), ("intact", "erased")):
        descriptor = dict(lang="en", index=i, view="article", condition=condition, sizes=[2, 9])
        hit = 1 + 4 * i
        labels.append(
            dict(
                **descriptor,
                publisher=i,
                doc=0,
                paragraph=0,
                offset=0,
                paragraph_cells=9,
                all_widths=[(hit, hit + 3, "p")],
            )
        )
        methods = {}
        for m in grade.MODELS:
            left = hit if m == "together" and condition == "intact" else 0
            methods[m] = dict(
                responses={
                    k: dict(picture="p" if left else "x", left=left, right=left + 3)
                    for k in grade.seal.ARMS
                }
            )
        views.append(dict(**descriptor, methods=methods))
    study = grade.merge(labels, views)
    r = grade.pairs(study, reps=30)
    assert r["n"] == 1 and r["totals"][grade.PRIMARY] == 1
    assert grade.results(study, reps=30)["contrasts"]["together.aligned - original.aligned"]["ci"] == [
        1.0,
        1.0,
    ]


def test_cluster_bootstrap_and_timing():
    x = grade.calculate([7, 11, 11], dict(new=[1, 0, 1], old=[0, 1, 1]), [("new", "old")], reps=500)
    d = x["contrasts"]["new - old"]
    assert d == dict(gain=1, loss=1, delta=0.0, ci=[-0.5, 1.0])
    log = [
        dict(model="m", sweep=i, duration=int(v * 1e6), address=True, ink=True, equal=True)
        for i, v in enumerate([1000, 6, 2, 4])
    ]
    v = speed.stats(log, ["m"], 1, 3)["m"]
    assert v["all_calls"] == 4 and np.isclose(v["sweep"], 4) and v["matched"]["equal"] == 4
