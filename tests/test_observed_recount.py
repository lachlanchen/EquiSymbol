"""Synthetic agreement checks without opening the registered pictures."""

import itertools
import numpy as np
from rapidfuzz.distance import Levenshtein
from research.observed_pages import audit as a, result


def test_names_and_short_edits():
    assert a.clean("ＨＥＬＬＯ 🐕 甲\u2003乙") == "hello🐕甲乙"
    assert a.clean(None) == ""
    words = ["".join(z) for n in range(4) for z in itertools.product("a水𠀀", repeat=n)]
    for x in words:
        for y in words:
            expected = Levenshtein.normalized_similarity(x, y)
            assert abs(expected - a.similarity(x, y)) < 2e-15


def test_recount_uses_adjacent_pairs_in_each_collection():
    rng = np.random.default_rng(4234)
    for sizes in ([3], [4, 8, 16], [1, 3, 2], [64, 32, 32, 32]):
        at = 0
        groups = []
        for n in sizes:
            groups.append((np.arange(at, at + n) * 1703 + 2319)[::-1])
            at += n
        x = rng.normal(size=(at, 2))
        for m in (101, 1024):
            goal = result.interval(x, result.draw_offsets(groups, m))
            fields = [[r[k] for k in ("mean", "low", "high")] for r in goal]
            np.testing.assert_allclose(
                a.endpoints(a.weights(sizes, m), x), fields, rtol=0, atol=1e-13
            )


def test_row_offsets_ignore_labels_and_reset_at_each_subset():
    first = [2319, 49182, 785, 31]
    second = [87328, 749, 12398, 688]
    numbered = [list(range(4)), list(range(4, 8))]
    np.testing.assert_array_equal(
        result.draw_offsets([first, second], 120), result.draw_offsets(numbered, 120)
    )
    np.testing.assert_array_equal(
        result.draw_offsets([second], 120), result.draw_offsets([numbered[0]], 120)
    )
