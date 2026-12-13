"""Unit boundaries for two questions per article, including pictures without any edited text."""

from research import grade_stream_hands as g
import pytest


def sample(arm, v, index, slot):
    substitute = arm == "hands" and v == "matched"
    selected = {"a"} if index else set()
    got = "aba" if substitute else "?b?"
    return dict(
        question=g.cells("a", got[0], selected),
        passage=g.cells("ba", got[1:], selected),
        answers={
            k: dict(exact=substitute and slot == 0, uses_mark=bool(index), mistaken_mark=False)
            for k in g.ARMS
        },
    )


def rows():
    for lang, count in [("en", 96), ("zh", 76)]:
        for j in range(count):
            for slot in (0, 1):
                yield dict(
                    lang=lang,
                    doc=j,
                    slot=slot,
                    editions={
                        v: {arm: sample(arm, v, j, slot) for arm in g.EYES} for v in g.trial.VIEWS
                    },
                )


def test_count_complete_mixed_questions_without_charging_empty_positions():
    tables, decision = g.metrics(list(rows()))
    assert decision["reading"] and decision["answer"] and decision["eligible"]
    for lang, n in [("en", 96), ("zh", 76)]:
        stats = tables[lang]["matched"]
        assert stats["gains"]["print"]["edited"]["lower"] == 1
        assert stats["gains"]["print"]["native"]["mean"] == 0.5
        a = stats["readers"]["hands"]
        assert a["edited"]["empty"] == 2 and a["edited"]["articles"] == n - 1
        assert a["edited"]["complete"] == 2 * n - 2 and a["edited"]["correct"] == 4 * n - 4
        assert a["answers"]["native"]["both"] == 0 and a["answers"]["native"]["with_mark"] == n - 1
        assert a["unaffected"]["all"] == 2 * n + 4
        assert tables[lang]["mixed"]["gains"]["field"]["native"]["lower"] == 0


def test_no_individual_repair_can_stand_in_for_another_article():
    data = list(rows())
    data[2], data[3] = data[3], data[2]
    with pytest.raises(AssertionError):
        g.metrics(data)
