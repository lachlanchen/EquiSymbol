import numpy as np
import pytest

from research.follow_ink import grade, generate
from research.follow_ink.study import ARMS


def entry(text, *, stop="stop"):
    return dict(
        stop=stop,
        valid=stop != "cap" and text is not None,
        text=text,
        size=3,
        feedback=[13, 45, 8],
        visible=str(text),
    )


def check(t, *, stop="stop"):
    p = np.array([[0.2, 0.7, 0.1], [0.9, 0.05, 0.05], [0.1, 0.8, 0.1]])
    return grade.grade(entry(t, stop=stop), "今A", [13, 45], [[[1, 1]], [[2, 1]]], p)


def test_whole_only_closed():
    x = check("今A")
    assert x["exact"] and x["literal"] and len(x["path"]) == 2
    assert x["path"][0]["hit"] and not x["path"][1]["hit"]
    assert x["first"]["mass"] == 0.7
    x = check(" 今Ａ ")
    assert x["exact"] and not x["literal"] and "path" not in x
    assert check("今a")["f1"] == 1 and not check("今a")["exact"]
    assert check("今AB")["contains"] and not check("今AB")["exact"]
    for t in (None, "今A"):
        y = check(t, stop="cap")
        assert (
            y["f1"] == 0
            and not y["valid"]
            and not y["contains"]
            and not y["exact"]
            and y["first"]["hit"]
        )
    assert list(grade.units(" 青，青!ÇＡ - 𠮷 12 ")) == ["青", "青", "ça", "𠮷", "12"]
    assert grade.f1("青青Hello", "青 HELLO") == pytest.approx(4 / 5)


def example(pages, correct_follow, correct_write, correct_public, donors=()):
    values = {
        "follow": correct_follow,
        "write": correct_write,
        "public": correct_public,
    }
    data = []
    for i in range(pages * 2):
        arms = {}
        for a in ARMS:
            y = i // 2 < values.get(a, 0)
            arms[a] = {
                v: check("今A" if (i in donors if v == "exchanged" else y) else "今")
                for v in generate.views(a)
            }
        data.append(dict(id=i, key=i // 2, lang="zh", arms=arms))
    return grade.outcomes(data)


def test_pairing_and_single_correct_donor():
    s, flags = example(6, 4, 3, 1, (0, 1, 3, 10))
    assert s["follow"]["photo"]["both"] == 4
    assert s["follow"]["photo"]["attention"]["both_first"] == 6
    assert flags["follow"]["primary"] == [False, False, True, True, False, False]
    assert s["follow"]["exchange"]["intact_only"] == 5
    assert s["follow"]["exchange"]["donor_only"] == 1
    assert s["follow"]["residual"]["gains"] == 8


def test_language_weights_and_choice():
    _, a = example(128, 64, 64, 0)
    _, b = example(80, 20, 20, 0)
    comp = grade.comparison(dict(en=a, zh=b))
    assert comp["mean"]["write-public/primary"]["delta"] == 0.375
    assert grade.choose(comp)["eligible"] == "write"
    _, b = example(80, 80, 0, 0)
    comp = grade.comparison(dict(en=a, zh=b))
    assert (
        grade.choose(comp)["eligible"] == "follow" and grade.choose(comp)["predictive"]
    )
    comp["zh"]["follow-public/typed"]["delta"] = -0.021
    assert grade.choose(comp)["eligible"] is None
    comp["zh"]["follow-public/typed"]["delta"] = -0.02
    assert grade.choose(comp)["eligible"] == "follow"
    comp["mean"]["follow-public/primary"]["ci"][0] = 0.0
    assert grade.choose(comp)["eligible"] is None
