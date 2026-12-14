from itertools import product
import numpy as np
from research.check_stream_expansion import distance, summary


def direct(a, b):
    last = list(range(1 + len(a)))
    for k, y in enumerate(b):
        cur = [k + 1]
        for j, x in enumerate(a):
            cur.append(min(cur[-1] + 1, last[j + 1] + 1, last[j] + (x != y)))
        last = cur
    return last[-1]


def test_cost():
    sequences = [z for n in range(7) for z in product([0, 5], repeat=n)]
    for a in sequences:
        for b in sequences:
            assert direct(a, b) == distance(a, b)
    for n in [65, 128, 192, 768]:
        a = np.random.default_rng(n).integers(4, size=n).tolist()
        b = a[n // 2 :] + a[: n // 2]
        assert direct(a, b) == distance(a, b)


def test_same_tokens_with_wrong_boundary_and_unseen():
    truth = np.array([[1, 2, 0, 0], [0, 0, 0, 0], [5, 0, 0, 0]])
    y = np.array([[1, 0, 0, 0], [2, 0, 0, 0], [5, 0, 0, 0]])
    records = np.array([(2,), (1,)], dtype=[("n", int)])
    visible = np.array([True, True, False])
    metrics, err, _ = summary(records, truth, y, visible, visible)
    assert err == {"different_owners_same_sequence": 1}
    assert metrics["pieces"]["whole"] == 2
    assert metrics["pieces"]["strict_exact"] == 0
    assert metrics["pieces"]["exact_cells"] == 1
    assert metrics["pieces"]["whole_on_visible"] == 1
