"""Synthetic answers. No project questions or readings required."""

from copy import deepcopy
import pytest
from research.printed_language import grade, recount, review


def fixture():
    answers = []
    pool = {}
    votes = {}
    for i in range(1, 17):
        for letter in "ab":
            pool[f"qa_{i:02d}_{letter}"] = dict(
                kind="qa", paired_group=i, answer="M O", group=f"pair{i}"
            )
    for i in range(1, 13):
        pool[f"book_{i:02d}"] = dict(kind="book", group=str(i % 2))
    for arm in ("original", "ink", "plane", "detail"):
        for key in pool:
            question = key.startswith("qa")
            for layout in (
                ("proportional", "fixed_cells") if question else ("fixed_cells",)
            ):
                for condition in (
                    ("normal", "question_blank", "passage_blank")
                    if question
                    else ("normal", "prefix_blank")
                ):
                    entry = f"{layout}__{key}_{condition}"
                    card = key if not question and condition == "normal" else None
                    if card:
                        votes[card] = {
                            "grade": "coherent",
                            "basis": "Plausible new content.",
                        }
                    v = "MO" if arm != "original" and condition == "normal" else "X"
                    answers.append(
                        dict(
                            arm=arm,
                            case=entry,
                            clear=True,
                            stop="stop",
                            size=len(v),
                            steps=3,
                            answer=v,
                            card=card,
                            seconds=0.1,
                        )
                    )
    return answers, votes, pool


def test_thresholds_and_independent_count():
    rows, votes, refs = fixture()
    for a in rows:
        if "proportional__qa_09_a_normal" == a["case"] and a["arm"] == "detail":
            a.update(steps=128, stop="cap")
    stats = grade.stats(grade.evaluate(rows, votes, refs))
    assert (
        stats["decision"]["ink"]["passed"]
        and not stats["decision"]["original"]["passed"]
    )
    assert not stats["decision"]["detail"]["passed"]
    check = recount.tally(rows, refs, votes)
    assert recount.verify(stats, check) == 42
    changed = deepcopy(stats)
    changed["decision"]["original"]["passed"] = True
    with pytest.raises(ArithmeticError):
        recount.verify(changed, check)


def test_joint_budget_and_masked_review():
    rows, votes, refs = fixture()
    v = next(a for a in rows if a["card"])
    v.update(steps=222, answer="M" * 641, size=641)
    assert not grade.evaluate([v], votes, refs)[0]["complete"]
    v.update(steps=222, answer="K" * 640, size=640)
    row = grade.evaluate([v], votes, refs)[0]
    assert row["complete"] and not row["short"]
    review.validate({"cards": list(votes)}, votes)
    with pytest.raises(ValueError):
        review.validate({"cards": list(votes)[1:]}, votes)
