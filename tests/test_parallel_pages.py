"""The primary unit is an article with related questions in all three editions."""

from copy import deepcopy
import numpy as np
import pytest
from research.parallel_pages import study as s, project, grade, recount, selection, seal


def test_single_grapheme_and_stopping():
    for letter in ("a", " A\n", "Ａ", "ⓐ"):
        assert grade.parse(letter, "close") == 0
        assert grade.parse(letter, "cap") == -1
    for text in (None, "", "AB", "Answer A", "A.", "甲", "α", "E", "1"):
        assert grade.parse(text, "stop") == -1
    assert grade.marks(dict(text="D", stop="stop"), 0, True)["correct"]
    assert not grade.marks(dict(text="D", stop="stop"), 0, False)["correct"]
    assert grade.marks(dict(text="C", stop="close"), 1, True)["chosen"] == 1


def synthetic(n):
    rng = np.random.default_rng(1719)
    gold = {j: int(rng.integers(4)) for j in range(n * 6)}
    records = []
    choices = {}
    for arm in s.ARMS:
        for i in range(n * 6):
            responses = {}
            for v in s.ROUTES:
                k = int(rng.integers(7))
                if arm == "plane" and v in ("print", "reverse"):
                    k = gold[i] if v == "print" else 3 - gold[i]
                stop = "cap" if k == 5 else "close"
                value = "ABCD?A."[k]
                replies = dict(text=value, stop=stop)
                responses[v] = grade.marks(replies, gold[i], v == "reverse")
                choices[arm, i, v] = (
                    (3 - k if v == "reverse" else k) if k < 4 else -1,
                    stop == "close",
                )
            records.append(
                dict(
                    row=i,
                    arm=arm,
                    lang=s.LANG[i // 2 % 3],
                    ordinal=i // 6,
                    answers=responses,
                )
            )
    return gold, records, choices


def test_weighted_recount_and_improvement():
    n = 11
    truth, rows, choices = synthetic(n)
    summary = grade.reduce(rows, n)
    assert summary["joint"] and summary["arms"]["plane"]["all_twelve"] == n
    assert recount.assess(n, summary, choices, truth)["intervals"] == 96
    changed = deepcopy(summary)
    changed["arms"]["ink"]["languages"]["zho_Hant"]["whole"] += 1
    with pytest.raises(AssertionError):
        recount.assess(n, changed, choices, truth)
    with pytest.raises(AssertionError):
        grade.reduce(rows[:-1], n)


def test_constant_letter_cannot_solve_both_orders():
    n = 5
    _, rows, _ = synthetic(n)
    for r in rows:
        r["answers"] = {
            v: grade.marks(dict(text="A", stop="stop"), 0, v == "reverse")
            for v in s.ROUTES
        }
    result = grade.reduce(rows, n)
    pooled = result["arms"]["plane"]["languages"]["equal_language"]
    assert pooled["views"]["print"]["correct"] == 30 and pooled["both"] == 0
    assert pooled["discordant"] == 30 and not result["joint"]


def test_exclusion_and_preservation():
    m = {i: dict(n=i, ask=f"Q{i}", page="Test.", options=list("ABCD")) for i in (1, 2)}
    assert selection.reason([m, m, m], set(), set()) is None
    assert selection.reason([m, m, m], {s.c.digest("q2")}, set()) == "old_course"
    changed = deepcopy(m)
    changed[2]["page"] = "other"
    assert selection.reason([m, changed, m], set(), set()) == "different_paragraphs"
    a = project.request(m[1], s.LANG[-1], reverse=True)
    assert "A. D\nB. C\nC. B\nD. A" in a and "選項" in a


def test_schedule_counts_every_presentation():
    turns = [
        dict(variants={v: dict(ids=[0] * i) for v in s.ROUTES})
        for i in (500, 400, 501, 700, 1900)
    ]
    groups = project.batches(turns)
    assert all(len(g) <= 8 and len(g) * max(c.n for c in g) <= 4096 for g in groups)
    assert sorted((c.i, c.key) for g in groups for c in g) == sorted(
        (i, k) for i in range(len(turns)) for k in s.ROUTES
    )
    rows = [
        dict(row=c.i, view=c.key, record=dict(feedback=[1], stop="close", size=4))
        for g in groups
        for c in g
    ]
    assert seal.count(rows, len(turns))["cases"] == 20
    with pytest.raises(ValueError):
        seal.count(rows[:-1], len(turns))
