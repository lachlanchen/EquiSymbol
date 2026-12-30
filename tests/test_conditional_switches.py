from itertools import product

from research.conditional_reading import switches as s


def test_two_rows_suffice_and_three_independent_columns_can_overstate():
    pair = [(1, 0, 0), (0, 0, 1)]
    assert s.solve(pair) == s.exhaust(pair) == 1
    assert sum(map(max, pair)) == 2
    assert s.solve([]) == 0
    for v in product((0.0, 0.25, 1.0), repeat=8):
        course = [(v[0], v[1], v[1]), v[2:5], v[5:8]]
        assert s.exhaust(course) == s.solve(course)


def test_breaks_follow_a_missing_paper_and_resets():
    rows = []
    for i, (joint, neutral, motion) in enumerate(
        [(1, 0, 0), (0, 0, 1), (0, 0, 0), (0.5, 1, 1)]
    ):
        obj = dict(
            break_at=(i == 0),
            failure=i == 2,
            joint=joint,
            neutral=neutral,
            motion=motion,
        )
        obj["input"] = dict(
            motion=i in (1, 3), entry=i in (1, 3), value=float(i in (0, 3))
        )
        obj["displaced"] = dict(motion=False, entry=False, value=joint)
        rows.append(obj)
    out = s.outcome(rows)
    assert out["runs"] == 2 and out["loose"] == 1 and out["failed"] == 1
    assert out["policy"]["input"]["lost_location"] == -0.25
    assert out["policy"]["input"]["gap"] == 0
