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


def test_camera_and_question_evidence(monkeypatch):
    from research.context_writing import free
    from radial.ilm.paper import BookInput

    doc = dict(
        key="en-test",
        id="hi",
        passage="One view of the river.",
        questions=["Which view?", "Which river?"],
    )
    face = BookInput("trained")
    cells = free.letter(face, doc["passage"]).cells
    stream = {
        "glyph": (cells, None, None),
        "clean": (cells, "c", None),
        "jpeg": (None, None, "ValueError"),
    }
    cases = list(free.turns(doc, face, stream))
    assert len(cases) == 8
    for slot in range(2):
        ref, blank, clean, bad = cases[slot * 4 : slot * 4 + 4]
        assert ref[0].page == clean[0].page
        assert ref[0].page != blank[0].page
        assert blank[0].length == ref[0].length and bad[0] is None
        assert bad[1]["failure"] == "ValueError"
        actual = free.phrasing.reading(doc["passage"], doc["questions"][slot], "en")
        assert ref[1]["ink"] == free.letter(face, actual).fingerprint
        assert ref[0].limit == 48
    assert len({d["uid"] for _, d in cases}) == 8
    assert free.original.numerical


def test_joint_free_contrasts_and_erasure():
    from research.context_writing import grade as g

    def row(y):
        scores = {}
        for label in g.LABELS:
            hit = int(label.startswith("context-") and label != "context-erased")
            if label == "context-jpeg":
                hit = y
            s = {k: 0 for k in g.FIELDS}
            s.update(exact=hit, f1=float(hit), literal=hit, eos=1)
            scores[label] = [dict(grades=s), dict(grades=s)]
        return scores

    data = [dict(key=k, scores=row(i % 2)) for k, i in product(g.r.NAMES, range(12))]
    report = g.summary(data, 512)
    result = g.verdict(report)
    assert result["primary"] and result["images"]
    assert report["macro"]["context-jpeg"]["both"] == 0.5
    assert report["comparisons"]["context-glyph/shape-glyph"]["interval"] == [1, 1]
    for d in data:
        d["scores"]["shape-jpeg"] = d["scores"]["context-jpeg"]
    result = g.verdict(g.summary(data, 512))
    assert result["primary"] and not result["images"]
    for d in data:
        d["scores"]["context-erased"] = d["scores"]["context-glyph"]
    result = g.verdict(g.summary(data, 512))
    assert not result["primary"] and not result["sensitive"]
    assert g.summary(data[:-12], 512)["macro"] is None


def test_absent_camera_is_retained_as_failure():
    from research.context_writing import grade as g

    x = g.score(
        None,
        dict(failure="ValueError", uid="q"),
        None,
        dict(key="en-news", passage="Here."),
        [(0, 4)],
        None,
        None,
    )
    assert x["grades"]["camera_failure"] == 1 and not x["grades"]["exact"]
    assert not x["grades"]["eos"]
    with pytest.raises(AssertionError):
        g.score(
            None,
            dict(failure=None, uid="q"),
            None,
            dict(key="en-news", passage="Here."),
            [(0, 4)],
            None,
            None,
        )


def test_no_promotion_from_a_partial_result():
    from research.context_writing.decision import decision

    groups = {k: {"context": {"passes": True}} for k in t.SEEDS}
    skills = {"context": {"passes": True}}
    answers = dict(primary=True, images=False)
    d = decision(answers, groups, skills, 256)
    assert d["candidate"] == "context" and not d["deployment_changed"] and not d["transfer"]
    assert decision(answers, groups, skills, 223)["candidate"] == "guided"
    for key, attr in [(answers, "primary"), (skills["context"], "passes")] + [
        (z["context"], "passes") for z in groups.values()
    ]:
        key[attr] = False
        assert decision(answers, groups, skills, 256)["candidate"] == "guided"
        key[attr] = True
