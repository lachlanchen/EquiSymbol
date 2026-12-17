from copy import deepcopy

from research.reader_storage import grade as g


def test_comparison():
    a = dict(
        length=5,
        question="scene",
        left=1,
        right=4,
        spelling=None,
        holes=[1],
        visual="one",
        evidence="shape",
        error=None,
        score=0.4,
    )
    same, drift = g.compare(a, a | dict(score=0.5))
    assert same["joint"] and not same["numerical"] and drift > 0
    for name, obj in (
        ("holes", []),
        ("evidence", "two"),
        ("left", 2),
        ("visual", "three"),
        ("spelling", "x"),
    ):
        assert not g.compare(a, a | {name: obj})[0]["joint"]
    fail = dict(length=5, question="scene", error="width")
    assert not g.compare(fail, fail)[0]["complete"]


def test_both_devices_and_writing():
    case = dict(agreements=dict(total=2856, joint=2856, complete=2856), quality_ok=True)
    items = {"cpu": deepcopy(case) | dict(pen=dict(agreements=dict(joint=32))), "cuda": deepcopy(case)}
    assert all(g.decide(True, items).values())
    items["cpu"]["pen"]["agreements"]["joint"] = 31
    assert g.decide(True, items)["reader"] and not g.decide(True, items)["both"]
    items["cuda"]["agreements"].update(joint=2828, complete=2828)
    assert g.decide(True, items)["reader"] and not g.decide(True, items)["strict_reading"]
    items["cuda"]["agreements"].update(joint=2827, complete=2827)
    assert not g.decide(True, items)["reader"]


def test_intervals():
    score = dict(scores={})
    for k in ["bound-sans", "bound-serif", "travel-sans", "travel-serif"]:
        for suffix in ["", "-erased"]:
            score["scores"][k + suffix] = [
                dict(slot=i, exact=True, spelling=True, both_criteria=True, strict=True, reachable=True)
                for i in range(2)
            ]
    for k in ("qwen-sans", "qwen-serif", "qwen-question"):
        score["scores"][k] = [dict(slot=i, exact=False) for i in range(2)]
    stats = g.paired.estimate(
        [score | dict(key=k) for k in g.r.NAMES], ("bound", "travel"), fresh=True, repeats=100
    )
    assert g.retained(stats["macro"]["bilingual"])["vs-bound-travel-serif:exact:pair"]["interval"] == [
        0.0,
        0.0,
    ]
