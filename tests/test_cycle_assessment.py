"""Validate grouping, strict comparisons and a change of only one viewing order."""

from research.reading_cycle import grade, study
from research.united_reading import recount as separate


def sample(n):
    for i in range(n):
        views = []
        for face in range(2):
            out = {}
            for k in study.ARMS:
                for tag in ("", "_no_question", "_no_passage", "_reverse"):
                    shift = i == 0 and tag == "_reverse" and k == "cycle" and face == 1
                    j = (i + int(shift)) % 4
                    ok = i % 4 == j
                    out[k + tag] = dict(
                        choice=j,
                        exact=ok,
                        ink=True,
                        correct=ok,
                        stop="complete",
                        tie=False,
                    )
            views.append(out)
        yield dict(
            id=str(i),
            doc=str(i // 3),
            index=i % 4,
            absent=i % 2 == 0,
            views=views,
            hits={k: all(r[k]["exact"] for r in views) for k in views[0]},
        )


def test_entire_passage_travels_and_all_criteria_required():
    items = list(sample(40))
    r = grade.report(items, "test")
    assert r["groups"] == 14 and r["n"] == 40
    assert r["models"]["cycle"]["order"] == dict(
        comparable=80, changed=1, failed_pair=0
    )
    assert r["transitions"]["cycle-cycle_reverse"]["gain"] == {"id": "0", "doc": "0"}
    assert r["paired"]["cycle-mean"]["ci"] == [0, 0]
    assert r["paired"]["cycle-cycle_reverse"]["delta"] == 0.025
    z = grade.gates({k: r for k in [*grade.OLD, "test"]})
    assert not z["qualified"] and not z["position"]
    assert z["criteria"]["keep_option"] and not z["criteria"]["reversal"]
    assert not z["criteria"]["size"]
    assert (
        separate.verify(
            dict(arms=r["models"], paired=r["paired"]),
            [(t["doc"], t["hits"]) for t in items],
            grade.SEED,
        )
        == 18
    )


def test_thresholds_include_exact_35_and_1():
    names = [
        "cycle-" + x
        for x in ["labels", "mean", "transfer", "cycle_no_question", "cycle_no_passage"]
    ]
    metrics = dict(
        n=500,
        models={"cycle": dict(solved=175, order=dict(comparable=100, changed=1))},
        paired={name: dict(ci=[0.001, 0.127]) for name in names},
    )
    old = {"paired": {"cycle-transfer": {"ci": [-0.029, 0.04]}}}
    z = {"test": metrics, **{k: old for k in grade.OLD}}
    assert grade.gates(z)["position"]
    metrics["paired"]["cycle-mean"]["ci"][0] = 0
    assert not grade.gates(z)["position"] and grade.gates(z)["qualified"]
    old["paired"]["cycle-transfer"]["ci"][0] = -0.03
    assert not grade.gates(z)["qualified"]


def test_failed_detection_counted_even_with_the_correct_number():
    items = list(sample(16))
    items[6]["views"][0]["cycle"].update(ink=False, exact=False)
    items[6]["hits"]["cycle"] = False
    result = grade.report(items, "test")
    s = result["models"]["cycle"]
    assert (s["singles"], s["solved"], s["selected"], s["lost"]) == (31, 15, 32, 1)
