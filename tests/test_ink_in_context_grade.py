from research.ink_in_context import grade as g
import copy
import pytest


def simulated(order, missing=False, condition=None):
    marks = [dict(rect=[j, 1, j + 1, 2], key=str(j)) for j in range(4)]
    target = {
        "first": marks,
        "second": [
            dict(rect=r["rect"], key=str(j))
            for r, j in zip(marks, [1, 0, 2, 3], strict=True)
        ],
    }
    views = {"plain": {"boxes": []}}
    for k, signs in target.items():
        drawn = copy.deepcopy(signs)
        if missing:
            drawn[0]["rect"] = [0, 5, 1, 6]
        candidates = [{"ink": r["key"]} for r in drawn]
        menu = {}
        for mode, names in g.run.HEADS.items():
            qs = []
            for j in range(2):
                out = {}
                for a in names:
                    i = order[j] if not condition or a == condition else 1 - order[j]
                    out[a] = dict(**candidates[i], pick=i, logs=[-0.3] * 4, opaque=True)
                qs.append(dict(arms=out))
            menu[mode] = qs
        views[k] = dict(
            boxes=[r["rect"] for r in drawn],
            candidates=candidates,
            views=menu,
            centers=[[i, 2] for i in range(4)],
            pixel_ids={"frame": "same"},
        )
    case = dict(methods=views, key="q", source="four", lang="zh", style="upright", i=99)
    return g.grade(dict(article=1), case, target)


def test_two_questions_and_exchange():
    x = simulated((0, 1))
    for r in x["arms"].values():
        assert x["available"] and r["all"] and not r["reverse"]
        assert r["opaque"] == 4 and r["individual"] == 4
    y = simulated((1, 0))
    z = simulated((0, 1), missing=True)
    f = simulated((2, 2))
    for key in g.run.ARMS:
        assert y["arms"][key]["reverse"] and not y["arms"][key]["all"]
        assert z["arms"][key]["individual"] == 2 and z["arms"][key]["other"] == 2
        assert not z["available"] and not z["arms"][key]["all"]
        assert f["arms"][key]["same"] == 2 and f["arms"][key]["distractor"] == 4


def test_intervals_by_paragraph():
    a = simulated((0, 1), condition="predict")
    b = simulated((1, 0), condition="predict")
    a.update(style="sans", source="two")
    b.update(style="serif", source="two")
    r = g.summarize([a, b], ("two", "zh"))
    assert r["units"] == 1
    assert r["arms"]["predict"]["both_prints"] == 0
    for other in ("place", "transfer", "appearance", "ordinary", "predict-reverse"):
        v = r["comparisons"]["predict-vs-" + other]
        assert v["bounds"] == [0, 0]
        assert v["gain"] == v["loss"] == 1
    with pytest.raises(ValueError):
        g.summarize([a, a], ("two", "zh"))


def test_separate_gates():
    r = simulated((0, 1), condition="predict")
    d = g.summarize([r], ("four", "zh"))
    assert d["comparisons"]["predict-vs-predict-reverse"]["bounds"] == [1, 1]
    items = {k + "-" + lang: copy.deepcopy(d) for k, lang in g.DOMAINS}
    assert not g.decide(items)["command"]
    for v in items.values():
        v["units"] = 40
    assert g.decide(items)["command"]
    items["two-zh"]["comparisons"]["predict-vs-place"]["bounds"][0] = 0
    result = g.decide(items)
    assert not result["gates"]["place"] and result["command"]
    items["four-en"]["comparisons"]["predict-vs-transfer"]["bounds"][0] = 0
    assert not g.decide(items)["command"]
