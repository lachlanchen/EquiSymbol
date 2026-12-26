from copy import deepcopy

import pytest

from research.recent_reading import select, grade, recount
from research.recent_reading import study as s
from research.visual_dialogue import common as c


def test_actual_permuted_cells():
    qs = ["从哪里出发？", "目的地在哪？"]
    lead = "从巴黎出发，直飞新加坡。"
    (a, b), (one, two), _ = select.twins(lead, qs, ["巴黎", "新加坡"])
    assert a == lead and b == "从新加坡出发，直飞巴黎。"
    assert one.cells[1] is two.cells[-3]
    pages = select.pages([one, two], qs)
    assert pages[0]["intact"].size == pages[1]["swap"].size
    assert select.twins(lead, qs, ["新加坡", "巴黎"])[1][1] == two
    with pytest.raises(ValueError):
        select.twins(lead, ["要去新加坡么？", qs[1]], ["巴黎", "新加坡"])
    with pytest.raises(ValueError):
        select.twins("文中有巴黎和巴黎。", qs, ["巴黎", "文中"])
    with pytest.raises(ValueError):
        select.twins(lead, qs, ["新加坡", "新加"])


def artificial():
    panel = dict(
        articles=24,
        cases=[
            dict(
                id=i,
                questions=[c.digest("A"), c.digest("B")],
                position=False,
                travel=i < 9,
            )
            for i in range(24)
        ],
        ready=True,
    )
    labels = [[str(i), "A", "F", "B", "W"] for i in range(24)]
    replies = []
    for arm in s.ARMS:
        for idx in range(24):
            for j in (0, 1):
                for v in s.VIEWS:
                    answer = "FW"[
                        j
                        ^ int(
                            v == "type_swap"
                            or (
                                v == "swap"
                                and (arm == "detail" or (arm == "plane" and idx < 5))
                            )
                        )
                    ]
                    if v.startswith("no_"):
                        answer = "X"
                    stop = "cap" if arm == "ink" and v == "intact" else "stop"
                    replies.append(
                        dict(
                            case=f"{idx}-{j}-{v}",
                            arm=arm,
                            article=idx,
                            question=j,
                            view=v,
                            answer=answer,
                            clear=True,
                            size=1,
                            steps=128 if stop == "cap" else 2,
                            visible=answer,
                            stop=stop,
                            seconds=0.1,
                        )
                    )
    return panel, labels, replies


def test_both_must_follow_the_swap_and_stop():
    p, labels, rows = artificial()
    items = list(grade.evaluate(rows, p, labels))
    old = {k: True for k in s.ARMS}
    old["detail"] = False
    stats = grade.statistics(p, items, old)
    detail = stats["decision"]["detail"]
    assert detail["improved_reliability"] and not detail["confirmed_qa"]
    assert not any(
        stats["decision"][x]["absolute"] for x in ("original", "plane", "ink")
    )
    assert stats["counts"]["original"]["printed"]["identical_after_hit"] == 48
    assert stats["counts"]["plane"]["printed"]["four"] == 5
    assert stats["counts"]["ink"]["views"]["intact"]["stopped"] == 0
    recount.tally(stats, p, rows, labels, items, old)
    wrong = deepcopy(stats)
    wrong["counts"]["plane"]["over_original"]["lower"] += 0.01
    with pytest.raises(AssertionError):
        recount.tally(wrong, p, rows, labels, items, old)
