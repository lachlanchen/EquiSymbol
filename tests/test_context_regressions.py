from itertools import product

from research.context_writing import translation as t
from research.context_writing import retention as r
from research.context_writing import replies

import numpy as np
import pytest


def score(i):
    return dict(grades=dict(ended_chrf=i / 5, ended_wrong=0.02, ended=1))


@pytest.mark.parametrize("task", list(t.SEEDS))
def test_identical_pair_resampling(task):
    table = []
    original = []
    corpus = ("opus",) if task == t.FRESH else t.grade.source.CORPORA
    for c, idx, dir in product(corpus, range(1, 6), ("en", "zh")):
        item = dict(key=c + str(idx), corpus=c, direction=dir)
        new = {k: score(idx if k != "shape" else 0) for k in replies.ARMS}
        new.update({k + "_inverse": score(0) for k in replies.ARMS})
        table.append(dict(item, outputs=new))
        other = {n: new["guided"] for n in t.prior_study.ARMS}
        other.update({n + "_inverse": score(0) for n in t.prior_study.ARMS})
        original.append(dict(item, outputs=other))
    saved = t.estimates(table, task=task, n=5, trials=200)
    assert np.isclose(saved["estimates"]["macro"]["value"]["context"], 0.6)
    verdict = t.decision(saved)
    assert verdict["context"]["passes"]
    assert not verdict["shape"]["passes"]
    if task != t.FRESH:
        ref = t.prior_study.estimates(original, additional=task == "additional", n=5, trials=200)
        for key, entry in ref["estimates"].items():
            check = "guided_minus_guided_mismatch"
            assert entry["differences"][check] == saved["estimates"][key]["differences"][check]


def test_earlier_gates():
    values = {}
    for x, n in zip(replies.ARMS, (3, 5, 4), strict=True):
        values[x] = {"books/all/compact": [(i, i // 2, dict(main=int(i >= n))) for i in range(50)]}
    scored = r.aggregate(values)
    remaining = r.gates(scored, list(scored))
    assert remaining["context"]["passes"] and not remaining["shape"]["passes"]
    one = values["context"]["books/all/compact"]
    one[3], one[4] = one[4], one[3]
    with pytest.raises(ValueError):
        r.aggregate(values)


def test_ordered_donors():
    labels = [
        dict(key=j, corpus="opus", direction=k, answer=k + str(j), id=k + str(j))
        for j in range(5)
        for k in ("en", "zh")
    ]
    split, other = t.groups_for(labels, t.FRESH)
    assert len(split) == 2 and len(other) == 10 and other["zh4"]["key"] == 0
    with pytest.raises(ValueError):
        t.groups_for(labels[:2], t.FRESH)
