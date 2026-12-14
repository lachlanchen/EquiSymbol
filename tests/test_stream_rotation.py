"""Ordinary interval editing and difficult assignment controls."""

from collections import Counter
from research import reserve_stream_rotation as data


def test_rotate():
    words = list(range(1, 24))
    sites = [(9, 12), (2, 4), (6, 7), (17, 19)]
    outside = list(range(100, 108))
    for mode, n in data.MODES.items():
        outputs = []
        for t in range(n):
            seq, bounds = data.revised(words, sites, mode, t, outside)
            assert len(seq) == dict(two=20, four=19, double=23, initial=23)[mode]
            outputs.append([seq[a:b] for a, b in bounds[:2]])
            if mode == "initial":
                assert outputs[-1][0][1:] == [11, 12] and outputs[-1][1][1:] == [4]
            elif mode == "double":
                assert all(seq[a] + 4 == seq[a + 1] and b == a + 2 for a, b in bounds)
        for slot in range(2):
            assert Counter(x[slot][0] for x in outputs) == Counter(outside[:n])


def test_decoy():
    row = dict(
        index=0,
        questions=["Who wrote books?", "Which writer acted?"],
        language="en",
        context="Ali spoke to Beau and talked about Jo.",
    )
    lab = [["Ali"], ["Beau"]]
    sites = data.enrol(row, lab, set())
    assert sites[:2] == [(0, 3), (13, 17)] and len(sites) == 4
    assert all(data.spaced(x, y) for x in sites for y in sites if x != y)
    assert data.enrol(row, lab, {"whowrotebooks?"}) == "previous_question"
    assert data.enrol(row | dict(questions=["Who is ALI?", "Which books?"]), lab, set()) == "visible"
    assert data.enrol(row | dict(context="Ali Beau"), lab, set()) == "no_decoys"
    assert data.enrol(row, lab + [[]], set()) == "ambiguous_span"


def test_chinese():
    row = dict(
        index=3,
        questions=["谁没有到？", "谁吃过饭？"],
        language="zh",
        context="小王已经到了，张三说今天忙。",
    )
    sites = data.enrol(row, [["张三"], ["小王"]], set())
    assert sites[:2] == [(7, 9), (0, 2)]
    assert len(sites) == 4 and sites[2][1] == sites[2][0] + 1


def test_other_construction():
    from research.audit_stream_rotation import reform

    t = dict(
        source=list(range(1, 24)), spans=[(9, 12), (2, 4), (6, 7), (17, 19)], tiles=list(range(100, 108))
    )
    for mode, n in data.MODES.items():
        for turn in range(n):
            page, bounds = data.revised(t["source"], t["spans"], mode, turn, t["tiles"])
            for slot in range(2):
                assert reform(t, mode, turn, slot) == (page, *bounds[slot])


def test_full_pairs_and_strata():
    import pytest
    from research import grade_stream_rotation as grade

    rows = []
    for lang, amount in zip(data.LANG, [2, 4]):
        for group in range(amount):
            for mode, n in data.MODES.items():
                for slot in range(2):
                    for t in range(n):
                        for e in (0, 1):
                            col = {}
                            for a in grade.ARMS:
                                yes = a == "worst" and (lang == "en" or group % 2) and not e
                                if a == "mean" and not e and slot == 0:
                                    yes = True
                                col[a] = grade.outcome(3, 4 if yes else 5, 3, 4)
                            rows.append(
                                dict(
                                    mode=mode,
                                    turn=t,
                                    slot=slot,
                                    erased=e,
                                    group=group,
                                    lang=lang,
                                    arms=col,
                                )
                            )
    x = grade.summarize(rows)
    assert x["by_language"]["zh/four/question"]["mean"]["exact"] == 16
    assert x["by_language"]["zh/four/question"]["mean"]["complete"] == 0
    assert x["by_language"]["zh/four/question"]["worst"]["complete"] == 2
    assert x["differences"]["four"]["worst-repeat"]["change"] == 0.75
    assert x["maximum_advantage"] and not x["transfer"]["mean"]
    with pytest.raises(AssertionError):
        grade.summarize(rows[:-1])
