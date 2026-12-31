"""Count visible whole fields even across role changes, independently of spelling."""

import numpy as np
from research.reading_across_pages import exposure as ex


class Marks:
    white = [10]

    def __getitem__(self, k):
        fields = [[i, 10, i] for i in range(16)]
        fields[12] = [2, 2]
        fields[13] = [6, 10, 10, 6]
        return np.asarray(fields[k], dtype=np.uint16)


def run():
    code = ex.fields(Marks())
    bank = ex.training(code, [dict(fields=[0, [[1, 2], [3, 4], [5, 6]]], pair=[1, 0])])
    meta = dict(
        fields=[9, [[7, 8], [11, 15], [3, 13]]], seen_body=False, seen_question=False
    )
    return meta, code, bank


def test_true_support_and_known_distractor():
    m, c, b = run()
    assert c(12) == c(2) and c(10) == b""
    r = ex.seen(m, [0, 1], c, b)
    assert r["new"] and r["strict"] and not r["coincident"]
    assert ex.seen(m, [2, 1], c, b)["bodies"] == 1
    assert not ex.seen(dict(m, seen_body=True), [0, 1], c, b)["new"]
    assert not ex.seen(m, None, c, b)["new"]


def test_question_and_cross_role():
    m, c, b = run()
    m["fields"][1][0][0] = 12
    t = ex.seen(m, [0, 1], c, b)
    assert t["new"] and not t["strict"]
    m["fields"][0] = 0
    assert not ex.seen(m, [0, 1], c, b)["new"]
    m["fields"][1][0][1] = 12
    m["fields"][1][1][1] = 4
    t = ex.seen(m, [0, 1], c, b)
    assert t["bodies"] == 2 and t["coincident"]
    wrong = ex.seen(m, [0, 2], c, b)
    assert wrong["bodies"] == 2 and not wrong["coincident"]


def test_groups_keep_empty_outcomes():
    m, c, b = run()
    scores = {
        k: dict(exact=1, original=1, support=1, located=1, cited=1, visible=1, f1=0.5)
        for k in ex.a.MODES
    }
    sample = dict(scores=scores, bad_fact=0, images=0)
    out = ex.grouping(
        [dict(sample, flags=ex.seen(m, k, c, b)) for k in (None, [0, 1], [1, 2])]
    )
    assert out["ambiguous"]["size"] == 1
    assert out["bodies"]["2"]["size"] == 0
    assert out["strict"]["totals"]["all"]["support"] == 1
    assert out["all"]["f1"]["linked"] == 1.5
