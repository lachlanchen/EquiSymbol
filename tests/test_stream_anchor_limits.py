"""Recover the extremes and counterexamples from the deployed raw alignment code."""

import numpy as np
from radial.stream_anchor_field import field, encode, DIAGONALS


def scan(q, p, d):
    x = np.array([*q, *p], dtype=np.int32)
    return field(x, len(q))[:, tuple(DIAGONALS).index(d)]


def test_relaxation_double_spends_one_question_cell():
    # An unrestricted bridge uses the same question cell for both endpoints.
    for d in DIAGONALS:
        a = scan([1], [1, 9, 1], d)
        assert a[1, 3] == a[1, 4] == 0
        assert a[1, 5] == a[1, 6] == 8


def test_saturated_marginals_do_not_identify_a_joint_gap():
    q = [1, 2, 3]
    p = [1, 4, 2, 3, 1, 2, 5, 3]
    for d in (2, 8):
        a = scan(q, p, d)
        assert a[1, 3] == a[1, 4] == a[6, 3] == a[6, 4] == 12
        # Omit everything from 1 through 6. The fixed outside is too short.
        assert p[:1] + p[7:] == [1, 3]
        assert a[1, 0] + a[6, 1] == 8


def test_full_score_disappears_in_projection():
    q = list(range(1, 29))
    intact = q[:14] + [29] + q[14:]
    altered = q[:7] + [30] + intact[7:]
    left = scan(q, intact, 2)[14, 3]
    after = scan(q, altered, 2)[15, 3]
    assert (left, after) == (112, 110)
    assert encode(np.asarray([left, after])).tolist() == [198, 198]
