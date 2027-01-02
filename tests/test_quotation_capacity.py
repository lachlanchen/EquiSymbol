from itertools import product
from research.full_script.capacity import counts


def test_all_monotone_pairs():
    def brute(row, b):
        return sum(
            1
            for i in range(len(row))
            for j in range(i + 1, min(i + b, len(row) + 1))
            if 1 not in row[i:j]
        )

    for n in range(9):
        for selection in product(range(3), repeat=n):
            old = tuple(2 if i == 2 else 1 for i in selection)
            new = tuple(2 if i else 1 for i in selection)
            for b in (0, 1, 2, 5, n + 1):
                z = counts(old, new, b)
                assert [z[k] for k in ("old_positions", "new_positions")] == [
                    brute(v, b) for v in (old, new)
                ]


def test_an_interior_bridge():
    left, right = 51, 46
    row = [2] * left + [1] + [2] * right
    assert counts(row, [2] * len(row))["added_positions"] == (left + 1) * (right + 1)
