import numpy as np
import pytest
import itertools
import hashlib
import struct

from research.assess_column_phase import score, f1, match, contrast
from research.emit_column_phase import verify
from research.column_phase_sources import transform

A = [0, 0, 10, 10]
B = [10, 0, 20, 10]
COL = [dict(rect=[0, 0, 20, 10], boxes=[A, B], multiple=[False, True])]
EXTRA = [29, 12, 34, 22]


def test_one_wide_proposal_cannot_earn_two_ties():
    one = score(COL, [[0, 0, 20, 10]], False, False)
    assert one["hit"] == 1 and one["whole"] == 0 and one["count_abs_error"] == 1
    assert f1(one) == 2 / 3
    split = score(COL, [[0, 0, 20, 10], A], False, False)
    assert split["hit"] == 2 and split["whole"] == 0 and split["multi_hit"] == 1
    assert split["complete"] == 1


def test_center_restriction_preserves_misses():
    s = score(COL, [A, EXTRA], False, True)
    assert s["outside"] == 1 and s["pred"] == 1 and s["hit"] == 1 and s["gold"] == 2
    assert score(COL, [A, EXTRA], False, False)["pred"] == 2


def test_order_and_empty():
    assert score(COL, [A, B], False, True)["whole"] == 1
    assert score(COL, [B, A], False, True)["whole"] == 0
    assert score(COL, [], False, True)["count_abs_error"] == 2
    assert score(COL, [A, B, B], False, False)["whole"] == 0
    assert f1(score([], [], False, False)) == 0


def test_order_comparison_is_separate_from_line_hits():
    second = dict(rect=[0, 10, 20, 20], boxes=[[0, 10, 20, 20]])
    got = score(COL + [second], [second["boxes"][0], A, B], False, False)
    assert got["inversions"] == got["comparisons"] == 1 and got["whole"] == 2
    held = score(COL + [second], [second["boxes"][0], A, B], False, False, np.array([0, 1, 1]))
    assert held["hit"] == 0


def test_target_midpoint_and_2d_control():
    one = score(COL, [[0, 5, 10, 80], [10, 0, 20, 5]], False, False)
    assert one["hit"] == 1 and one["square"] == 0
    with pytest.raises(ValueError):
        score(COL, [[5, 0, 4, 1]], False, False)


def test_vertical_and_turn():
    row = [dict(rect=[0, 0, 10, 20], boxes=[A, [0, 10, 10, 20]])]
    assert score(row, [[0, 0, 10, 10], [0, 10, 10, 20]], True, False)["whole"] == 1
    assert np.allclose(transform([0, 0, 8, 4], 90, 20, 10, 10, 20), [0, 12, 4, 20])


def test_exhaustive_cardinality():
    for use in itertools.product(range(2), repeat=9):
        mask = np.array(use).reshape(3, 3)
        reference = max(
            sum(mask[p, q] for p, q in enumerate(v)) for v in itertools.permutations(range(3))
        )
        assert sum(match(list(zip(*np.nonzero(mask))), 3, 3) >= 0) == reference


def test_draws_keep_the_two_sides_of_a_leaf_together():
    def one(n):
        return dict(hit=n, pred=1, gold=1)

    p = [
        dict(leaf=x, page=i, source="a", scores=dict(auto=dict(phase=one(1), rate=one(y))))
        for i, (x, y) in enumerate([(0, 0), (0, 1), (1, 1)])
    ]
    c = contrast(p, "auto", "rate", np.array([[0, 0], [1, 1], [0, 1]]))
    assert c["mean"] == 1 / 3 and c["gains"] == 1 and c["first_gain"]["page"] == 0
    assert np.allclose(c["interval"], [1 / 60, 0.5 - 0.5 / 60])


def test_address_authentication_checks_all_rgba_bytes():
    v = np.zeros((10, 10, 4), np.uint8)
    p = dict(
        n=1, bytes=v.nbytes, sha256=hashlib.sha256(struct.pack("<IIII", *A) + v.tobytes()).hexdigest()
    )
    seq = [{"phase": dict(boxes=[A])}]
    verify(p, seq, v)
    v[0, 0, 1] = 1
    with pytest.raises(ValueError):
        verify(p, seq, v)
