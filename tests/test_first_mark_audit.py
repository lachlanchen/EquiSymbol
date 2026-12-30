"""Independent path checks and promotion boundaries on artificial responses."""

from types import SimpleNamespace as Box
import math
import pytest
from research.first_mark import check, grade, seal
from equisymbol.first_mark import END


def test_mixture_scores_use_the_same_actual_path():
    actions = {1: (3, 4), 2: (4,), END: ()}
    book = Box(actions=actions, cells=(None, None, None, "x", "y"))
    logits = [
        (math.log(0.7), math.log(0.5)),
        (math.log(0.2), math.log(0.9)),
        (math.log(0.9), math.log(0.3)),
    ]
    trace = []
    u = v = w = 0.0
    for k, (a, b) in zip([1, 2, END], logits, strict=True):
        u += a
        v += b
        lp = math.log((math.exp(u) + math.exp(v)) / 2)
        trace.append([k, a, b, lp - w, 0.25])
        w = lp
    row = dict(trace=trace, stop="eos")
    tape, delta = seal.replay(book, row, "mixed")
    assert delta < 1e-12 and tape == ("x", "y", "y")
    trace[1][3] = math.log((0.2 + 0.9) / 2)
    with pytest.raises(AssertionError):
        seal.replay(book, row, "mixed")


def test_material_must_match_even_if_answer_is_correct():
    root = dict(
        stop="complete",
        page="id",
        question="q",
        query_cuts="a",
        cuts="b",
        cuts_between_views=[],
        answer="c",
        original="d",
        boxes=[],
        start=0,
        end=1,
        word=None,
        turn=1,
        previous=False,
        probability=0.8,
    )
    assert seal.match(root, root) == (0.0, 0)
    with pytest.raises(AssertionError):
        seal.match(root, root | dict(cuts="x"))


def test_gates_are_joint_and_strict():
    def case():
        return dict(
            all=dict(
                n=20,
                scores=dict(mixed=dict(valid=19), adapted=dict(valid=19)),
                paired={
                    a + "-" + b: dict(interval=[0.01, 0.2]) for a, b in grade.LINKS
                },
            )
        )

    groups = dict(val=case(), test=case())
    assert grade.decision(groups)["application"] == "mixed"
    test = groups["test"]["all"]
    test["paired"]["mixed-adapted"]["interval"][0] = -0.009
    assert grade.decision(groups)["application"] == "mixed"
    assert not grade.decision(groups)["qualifies"]["gain"]
    test["paired"]["mixed-adapted"]["interval"][0] = -0.01
    assert grade.decision(groups)["application"] == "adapted"
    groups["val"]["all"]["scores"]["adapted"]["valid"] = 18
    assert grade.decision(groups)["application"] is None


def test_resampling_keeps_whole_stories_and_duplicate_questions():
    rows = [
        dict(
            title=key,
            scores={
                name: dict(f1=(i + j) % 8 / 8) for j, name in enumerate(grade.MODES)
            },
        )
        for i, key in enumerate("aabbccdeee")
    ]
    assert check.intervals(rows, grade.contrast(rows)) < 1e-12
