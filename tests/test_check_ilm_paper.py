import numpy as np
from research.check_ilm_paper import compare, pool, hit_sets


def test_merged():
    r = np.array([[5, 4], [15, 4], [26, 4], [36, 4]])
    view = [
        (
            ((0, 0, 10, 9), (10, 0, 20, 9), (20, 0, 30, 9), (30, 0, 40, 9)),
            ((0, 0, 20, 9), (20, 0, 30, 9), (30, 0, 40, 9)),
        )
    ]
    s = compare(r, view, False)
    assert s["aligned"] == s["exact"] and s["aligned"]["coverage"] == 1
    assert s["aligned"]["several"] == 1 and s["index"]["conflict"] == 3
    assert s["equal"]["coverage"] == 0
    row = dict(scores=s, leaf=1, rows=1, targets=4, measurements=[dict(n=4), dict(n=3)], chunks=1)
    called = pool([row, row])
    assert called["qualifies"] and called["paired"]["equal"]["lower"] == 1
    assert called["leaves"] == 1 and called["pages"] == 2


def test_disagreement_remains_and_empty():
    r = np.array([[4, 1], [8, 2]])
    a = ((0, 0, 4, 3), (4, 0, 8, 3), (8, 0, 12, 3), (12, 0, 16, 3))
    b = ((0, 0, 4, 3), (4, 4, 8, 7), (8, 0, 12, 3), (12, 1, 16, 4))
    assert hit_sets(r, a) == [set(), {0}, {1}, set()]
    s = compare(r, [(a, b), (a, b)], False)
    assert s["aligned"]["empty"] == 4 and s["aligned"]["conflict"] == 2
    assert s["aligned"]["covered"] == 1 and s["aligned"]["one"] == 2
