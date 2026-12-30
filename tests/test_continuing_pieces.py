"""Exact coverage in the exploratory post-test count."""

from itertools import product
from research.continuing_ink.pieces import (
    contains,
    pieces,
    shared_training,
    tally,
    words,
)


def test_minimum_by_enumerating_all_splits():
    a, b = tuple("aba"), tuple("bd")
    sources = {
        t[i:j] for t in (a, b) for i in range(len(t)) for j in range(i + 1, len(t) + 1)
    }
    for n in range(1, 6):
        for t in product("abdX", repeat=n):
            options = []
            for mask in range(1 << (n - 1)):
                cuts = [0] + [k + 1 for k in range(n - 1) if mask >> k & 1] + [n]
                if all(t[i:j] in sources for i, j in zip(cuts, cuts[1:])):
                    options.append(len(cuts) - 1)
            assert pieces(t, a, b) == min(options, default=None)
            assert (contains(a, t) or contains(b, t)) == (t in sources)


def test_training_containment():
    examples = ["this is an old field book", "two dark birds", "field trip"]
    requests = {
        words(t)
        for t in ["two dark birds", "dark birds field", "old field book", "field"]
    }
    assert shared_training(
        requests, iter({"answer": t} for t in examples)
    ) == requests - {words("dark birds field")}


def test_two_places_and_one_place():
    q = words("What did the bird lose?")
    p = words("The bird lost a feather. It lost the feather in the rain.")
    assert tally(words("LOST A feather in the rain?"), set(), p, q) == "passage"
    assert tally(words("Bird lost the rain."), set(), p, q) == "two_runs"
    assert tally(words("bird lost tail."), set(), p, q) == "new_words"
