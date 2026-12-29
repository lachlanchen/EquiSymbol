"""Numerical scoring and immutable requests for the public application check."""

from research.document_eye import examples as x, browser


def test_questions_without_sources():
    x.check()
    examples = list(x.cases())
    assert len(examples) == 9
    for first, second in zip(examples[:3], examples[3:6], strict=True):
        assert (
            first["expected"] != second["expected"]
            and first["question"] == second["question"]
        )
    assert max(len(r["question"]) for r in examples) <= 96
    assert len(set(r["name"] for r in examples)) == len(examples)


def test_decimal_separator_and_status():
    assert browser.score("１４:２０", "14:20", True, True)["strict"]
    dropped = browser.score("1420", "14:20", True, True)
    assert dropped["normalized"] and not dropped["strict"]
    assert not browser.score("14:20", "14:20", False, True)["strict"]
    assert not browser.score("", "", True, False)["normalized"]


def test_report_keeps_the_same_answer_wrong():
    cases = list(x.cases())
    for i, r in enumerate(cases):
        r["outcomes"] = {
            "test": browser.score(
                cases[i % 3]["expected"], r["expected"], True, r["numeric"]
            )
        }
    counted = browser.scorecard(cases)
    assert counted["test"]["strict"] == dict(notices=3, article=0, changes=0)
