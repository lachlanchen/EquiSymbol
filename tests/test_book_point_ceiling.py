from itertools import product
from research.book_point_ceiling import capacity, limit


def test_capacity():
    options = [{0}, {1}, {0, 1}, set()]
    for a, b, c, d in product(options, repeat=4):
        optimum = max(
            int(x in a and y in b) + int(x in c and y in d) for x, y in product(range(2), repeat=2)
        )
        assert capacity([a, c], [b, d]) == optimum
    assert capacity([], []) == 0


def test_knapsack():
    options = [(0, 0), (0, 3), (2, 1), (2, 4), (3, 2)]
    for items in product(options, repeat=3):
        for k in range(10):
            brute = max(
                sum(q * v[1] for q, v in zip(use, items))
                for use in product([0, 1], repeat=len(items))
                if sum(q * v[0] for q, v in zip(use, items)) <= k
            )
            assert limit(items, k) == brute
