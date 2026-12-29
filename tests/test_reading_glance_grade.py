"""Synthetic disagreements, incomplete answers and a damaged paired record."""

import pytest

from research.reading_glance import grade, recount, study


def data():
    samples = []
    clock = []
    targets = {}
    pairs = [
        ("Ａβ", "aβ", "Aβ"),
        ("气候", "气", "气候"),
        ("7", "7", "7"),
        ("", "", "山"),
        ("a", "a", "B"),
        ("", "／", "/"),
    ]
    for i, (small, wide, correct) in enumerate(pairs):
        raw = {}
        clock.append(
            dict(index=i, photo=str(i), seconds=dict(through_readback=(i + 1) / 8))
        )
        targets[i] = dict(answer=list(correct))
        for name in study.ARMS:
            answer = small if name == "guided" else wide
            done = i != 2 or name != "guided"
            raw[name] = dict(
                answer=dict(
                    text=answer,
                    valid=done,
                    stop="close" if done else "cap",
                    feedback=[0],
                ),
                bands=None if name in {"whole", "wide", "original"} else dict(score=1),
                seconds=dict(total=0.5, encode=0.1, respond=0.35, planning=0.05),
                page_positions=128,
                prompt_positions=193,
                view=name,
                photo=(i + 1) % len(pairs) if name == "other_p" else i,
            )
        samples.append(dict(index=i, source=str(i), arms=raw))
    rows = list(grade.scores(samples, targets, clock))
    return samples, clock, targets, rows


def test_missing_and_shared_mistakes():
    _, _, _, rows = data()
    stats = grade.summarize(rows)
    assert stats["agreement"]["agree"] == dict(n=2, correct={"guided": 1, "wide": 1})
    assert stats["agreement"]["identical"] == 1
    assert stats["agreement"]["repeated_errors"] == 1
    assert stats["summary"]["guided"]["exact_count"] == 2
    assert stats["summary"]["guided"]["literal_count"] == 1
    assert rows[2]["arms"]["guided"]["lcs"] == 0
    assert rows[0]["arms"]["original"]["front"] == 0
    assert rows[-1]["arms"]["other_p"]["front"] == 0.125


def test_scalar_recount_and_false_improvement():
    samples, clock, targets, rows = data()
    result = grade.summarize(rows)
    result["seed"] = study.SEED
    args = (result, samples, {i: r["answer"] for i, r in targets.items()}, clock, rows)
    a = recount.recount(*args)
    assert a["intervals"] == 24 and not a["decision"]["improved"]
    result["pairs"]["whole"]["lcs"]["interval"][0] += 0.0001
    with pytest.raises(AssertionError):
        recount.recount(*args)


def test_empty_or_same_views_not_consensus():
    samples, *_ = data()
    arms = samples[0]["arms"]
    assert grade.agree(arms) == (True, False)
    arms["guided"]["bands"]["score"] = 0
    assert grade.agree(arms) == (False, False)
    arms["guided"]["bands"]["score"] = 1
    arms["guided"]["view"] = arms["wide"]["view"]
    assert grade.agree(arms) == (False, False)


def test_comparing_the_same_truth_with_repetition():
    import itertools

    strings = [
        "".join(s) for i in range(5) for s in itertools.product("人A!", repeat=i)
    ]
    for a in strings:
        answer = dict(valid=True, stop="stop", text=a)
        for b in strings:
            m = grade.old.evaluate(a, b, 0, 0, 0)
            assert recount.measures(answer, b) == (
                m["lcs"],
                m["normalized"],
                m["literal"],
            )
