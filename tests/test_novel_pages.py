import json
from types import SimpleNamespace

import numpy as np
import pytest
from research.novel_pages import study as s, reserve as v, grade, recount as second
from research.twin_print import draw
from research.visual_dialogue import common as c


def article():
    p = "今天西门开，东门关闭。"
    qs = []
    for i, (q, a) in enumerate(
        [("哪个门开？", "西门"), ("开放吗？", "西门开"), ("关闭哪一个门？", "东门")]
    ):
        qs.append(
            dict(
                question=q,
                answers=[dict(text=a, answer_start=p.index(a))],
                id="n" + str(i),
            )
        )
    return dict(paragraphs=[dict(context=p, qas=qs)], title="title_2")


def test_roles():
    x = article()
    y = x["paragraphs"][0]
    p, q = y["context"], y["qas"][0]["question"]
    for face in draw.LAYOUTS:
        full = np.asarray(v.printed(p, q, face, "normal"))
        a = np.asarray(v.printed(p, q, face, "no_question"))
        b = np.asarray(v.printed(p, q, face, "no_passage"))
        assert np.array_equal(full, np.minimum(a, b))
        assert np.any(a != full) and np.any(b != full)
        assert not np.any((a != full) & (b != full))
    assert v.rank("A") != v.rank("A ")
    items, keys, count = v.choose(
        [x, x], set(), set(), SimpleNamespace(overlaps=lambda p: False)
    )
    assert count["passages"] == {"included": 1, "repeat_passage": 1}
    assert [r["k"] for r in items[0]["prompts"]] == [0, 2]
    assert len(keys[0]["addresses"]) == 2
    assert {v.normal(q)} and v.normal(" Ａab C") == "aabc"


def test_cap():
    k = dict(gold=[dict(text="两座")])
    x = dict(answer=" 两 座", stop="close", size=5, clear=True, steps=5)
    assert grade.decode(x, k)["exact"]
    for name, value in (
        ("stop", "cap"),
        ("size", 129),
        ("clear", False),
        ("answer", "两座。"),
    ):
        assert not grade.decode(x | {name: value}, k)["exact"]


def test_recount(tmp_path, monkeypatch):
    books = [article()]
    h = tmp_path / "books"
    h.write_text(json.dumps(dict(data=books)))
    monkeypatch.setattr(s, "TRIAL", h)
    monkeypatch.setattr(s, "SOURCE", c.sha(h))
    for name in ["QUESTIONS", "GOLD", "LEDGER"]:
        monkeypatch.setattr(s, name, tmp_path / (name + ".gz"))
    one, two, _ = v.choose(
        books, set(), set(), SimpleNamespace(overlaps=lambda p: False)
    )
    assignments = [dict(one[0], article=i) for i in range(5)]
    keys = [dict(two[0], article=i) for i in range(5)]
    items = []
    for r in assignments:
        for m in s.ALL:
            for face in draw.LAYOUTS:
                for q, t in enumerate(r["prompts"]):
                    plan = t["hashes"][face]
                    shown = plan[m if m.startswith("no_") else "normal"][
                        int(not m.startswith("raw_"))
                    ]
                    reply = "西门" if q == 0 else "东门"
                    if (
                        m != "flow_plane"
                        and (r["article"] + int(m == "raw_plane") + q) % 2
                    ):
                        reply = "西"
                    items.append(
                        dict(
                            id=r["id"],
                            article=r["article"],
                            mode=m,
                            layout=face,
                            question=q,
                            edition="title",
                            shown=shown,
                            answer=reply,
                            stop="stop",
                            clear=True,
                            size=len(reply),
                            steps=2,
                            seconds=0.3,
                        )
                    )
    sample = dict(
        files=dict(
            questions=c.rows(s.QUESTIONS, assignments), references=c.rows(s.GOLD, keys)
        ),
        panels=5,
        responses=c.rows(s.LEDGER, items),
    )
    seal = dict(ledger=sample["responses"], records=len(items))
    rep = grade.results(*grade.evaluate(sample))
    assert rep["counts"]["flow_plane"]["passage"] == 5
    assert second.recount(sample, seal, rep)["passed"]
    rep["paired"]["flow_plane-raw_plane"]["passage"]["positive"] = 0
    with pytest.raises(AssertionError):
        second.recount(sample, seal, rep)
