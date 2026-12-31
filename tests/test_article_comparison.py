"""Small label-independent fixtures for addressed questions and cluster uncertainty."""

import random
from itertools import combinations, permutations
from research.article_views import check, grade


def exhaustive(points, truth):
    def adjacent(p, v):
        a, b, x, y = v
        gap = (y - b) / 4
        return a - gap <= p[0] <= x + gap and b - gap <= p[1] <= y + gap

    for n in reversed(range(1, min(len(points), len(truth)) + 1)):
        for ps in combinations(points, n):
            for vs in permutations(truth, n):
                if all(adjacent(p, v) for p, v in zip(ps, vs, strict=True)):
                    return n
    return 0


def test_injective_matching_with_repeated_marks_and_distractors():
    rng = random.Random(52)
    for _ in range(42):
        points = [
            (rng.randrange(12), rng.randrange(8)) for _ in range(rng.randrange(5))
        ]
        truth = [(x, 0, x + 1, 4) for x in (1, 5, 6, 10)]
        n = exhaustive(points, truth)
        assert n == check.located(points, truth) == len(grade.align(points, truth))


def trial(stratum, group, ident, a, b):
    def reply(hit):
        return dict(hit=hit, known=True, owner=True, exact=hit)

    return dict(
        id=ident,
        stratum=stratum,
        group=group,
        answers=dict(Across=reply(a), Inside=reply(b), Joint=reply(a)),
    )


def test_one_paired_count_per_report():
    data = [
        trial("left", 0, 0, True, True),
        trial("left", 0, 1, True, False),
        trial("right", 1, 2, False, True),
        trial("right", 1, 3, False, False),
    ]
    result = grade.contrasts(data, [("Inside", "hit"), ("Joint", "exact")])
    check.compare(data, grade.totals(data, False), result)
    assert result["Inside_hit"] == dict(
        delta=0, interval=[0, 0], gain=1, loss=1, first={"gain": 1, "loss": 2}
    )
    assert result["Joint_exact"]["gain"] == result["Joint_exact"]["loss"] == 0


def test_unequal_articles_are_pooled_by_questions():
    data = [trial("en", 1, 0, True, False)] + [
        trial("en", 0, i, False, True) for i in range(1, 5)
    ]
    result = grade.contrasts(data, [("Inside", "hit")])
    check.compare(data, grade.totals(data, False), result)
    assert result["Inside_hit"]["delta"] == -0.6 and result["Inside_hit"][
        "interval"
    ] == [-1.0, 1.0]


def test_application_and_primary_evidence_are_separate():
    v = dict(
        n=66,
        groups=33,
        methods=dict(
            Across=dict(hit=33, both=9), Inside=dict(hit=33), Joint=dict(hit=20)
        ),
    )
    d = {
        k: {"interval": [low, 0.2]}
        for k, low in (
            ("Inside_hit", 0),
            ("Screenshots_hit", 0.1),
            ("Displaced_exact", 0.2),
        )
    }
    z = grade.decision(v, d)
    assert z["offer"] and not z["primary"]
    v["methods"]["Across"]["both"] = 8
    assert not grade.decision(v, d)["offer"]
