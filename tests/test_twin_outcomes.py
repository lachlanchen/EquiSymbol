"""Synthetic paired records under both original grading conventions."""

from copy import deepcopy
import json
import numpy as np
import pytest
from research.twin_print import grade, recount, draw
from research.visual_dialogue import common as c


def mock():
    n = 8
    panel = {"articles": 32, "cases": []}
    labels = []
    for i in range(32):
        a, b = "which side?", "which shoe?"
        labels.append([str(i), a, "left", b, "right"])
        panel["cases"].append(
            dict(
                id=i,
                questions=[c.digest(q.encode()) for q in (a, b)],
                travel=False,
                position=False,
            )
        )
    pool = {
        f"qa_{j:02d}_{side}": dict(kind="qa", paired_group=j, answer=side)
        for j in range(1, 17)
        for side in ("a", "b")
    }
    languages = []
    for j in range(n):
        languages.append(
            (
                dict(
                    id=str(j),
                    passage=f"甲和乙{j}",
                    examples=[
                        dict(question=k) for k in ("第一个字？", "最后一个汉字？")
                    ],
                ),
                ("甲", "乙"),
            )
        )
    rows = []

    def add(arm, panel, case, view, z, row, images=None, **kw):
        rows.append(
            dict(
                arm=arm,
                case=case,
                panel=panel,
                view=view,
                row=row,
                source="s",
                images=images or [],
                seconds=0.0,
                raw=z,
                visible=z,
                packet=z,
                answer=z,
                stop="close",
                size=len(z),
                steps=3,
                clear=True,
                **kw,
            )
        )

    for a in grade.s.ARMS:
        for j, (r, words) in enumerate(languages):
            for q, word in enumerate(words):
                for index, f in enumerate(draw.LAYOUTS):
                    h = grade.draw_hash(
                        draw.page(r["passage"], r["examples"][q]["question"], f)
                    )
                    answer = " " + word + " " if a != "plane" or index else words[1 - q]
                    add(
                        a,
                        "reserved",
                        str(j),
                        "normal",
                        answer,
                        j * 4 + 2 * q + index,
                        [h],
                        layout=f,
                        question=q,
                        article=j,
                    )
                    rows[-1]["source"] = h
        row = 0
        for f in draw.LAYOUTS:
            for trip in pool:
                for v in ("normal", "passage_blank", "question_blank"):
                    add(
                        a,
                        "pilot",
                        f + "__" + trip + "_" + v,
                        v,
                        trip[-1] if v == "normal" else "?",
                        row,
                    )
                    row += 1
        row = 0
        for j in range(32):
            for q in (0, 1):
                for v in grade.news.s.VIEWS:
                    word = ("left", "right")[q ^ int("swap" in v)]
                    add(
                        a,
                        "news",
                        f"{j}-{q}-{v}",
                        v,
                        word if "no_" not in v else "n/a",
                        row,
                        article=j,
                        question=q,
                    )
                    row += 1
    rows.sort(key=lambda r: grade.seal.write.PANELS.index(r["panel"]))
    return rows, languages, pool, panel, labels


def test_both():
    args = mock()
    rep, rows = grade.summarize(*args)
    json.dumps(rep)
    a = rep["scores"]["affinity"]
    assert a["reserved"]["four"] == 8 and a["news_floor"]
    assert (
        a["pilot"]["decision"]["qa_only"] and a["pilot"]["decision"]["passed"] is None
    )
    assert (
        rep["effects"]["mean-plane"]["passed"]
        and not rep["effects"]["affinity-mean"]["passed"]
    )
    buckets = recount.count(rep, args[0], rows, args[1], args[2], args[-1])
    assert buckets == dict(reserved=96, pilot=576, news=1152)
    corrupt = deepcopy(rows)
    corrupt[0]["exact"] = not corrupt[0]["exact"]
    with pytest.raises(AssertionError):
        recount.count(rep, args[0], corrupt, args[1], args[2], args[-1])


def test_terminal():
    native, held, *_ = mock()
    t = [r for r in native if r["panel"] == "reserved" and r["arm"] == "mean"]
    t[0]["stop"] = "cap"
    t[0]["steps"] = 128
    t[4]["clear"] = False
    t[8].update(size=129, answer=" " * 128 + "甲")
    r, bits = grade.stats(list(grade.test_rows(t, held)), 8)
    assert (
        r["four"] == 5
        and r["histogram"] == [0, 0, 0, 3, 5]
        and list(bits[:3]) == [0, 0, 0]
    )
    t[1]["images"] = ["bad"]
    with pytest.raises(AssertionError):
        list(grade.test_rows(t, held))


def test_second_interval():
    rng = np.random.default_rng(75)
    for n in (48, 63, 96):
        a, b = rng.integers(2, size=(2, n), dtype=np.int8)
        draws = np.random.default_rng(1200792).integers(n, size=(10000, n))
        r = grade.paired(a, b, draws)
        y = recount.interval(a.astype(bool), b.astype(bool))
        assert all(abs(r[k] - v) < 1e-14 for k, v in y.items())
