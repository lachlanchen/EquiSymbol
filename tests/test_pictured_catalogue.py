"""Use a complete tiny tree to compare every partial allocation and stopping decision."""

from fractions import Fraction
from itertools import product
import math

import numpy as np
import pytest

from equisymbol.visual_dialogue import catalogue_law as law


def independent(inventory, read, budget):
    names = [x.encode() for x in inventory.names]
    frontier = {(): Fraction(1)}
    low = {x: Fraction() for x in names}

    def emitted(path):
        return b"".join(inventory.pieces[i] for i in path)

    visited = []
    witness = {}

    def update(path):
        z = read(path)
        legal = [*range(len(inventory.pieces)), *inventory.stops]
        m = max(z[i] for i in legal)
        x = {i: 1 + math.floor(math.exp(z[i] - m) * (2**44)) for i in legal}
        # For these chosen scores NumPy and scalar exp have the same floors.
        prior = frontier.pop(path)
        for i, w in x.items():
            v = prior * Fraction(w, sum(x.values()))
            branch = path + (i,)
            if i in inventory.stops:
                key = emitted(path)
                if key in low:
                    low[key] += v
                    if key not in witness or (-v, branch) < witness[key]:
                        witness[key] = (-v, branch)
            elif any(y.startswith(emitted(branch)) for y in names):
                frontier[branch] = v

    for _ in range(budget + 1):
        p = min(frontier, key=lambda x: (-frontier[x], x))
        visited.append(p)
        update(p)
        upper = {
            y: v + sum(m for p, m in frontier.items() if y.startswith(emitted(p)))
            for y, v in low.items()
        }
        top = min(names, key=lambda y: (-low[y], y)) if max(low.values()) > 0 else None
        rival = max((v for y, v in upper.items() if y != top), default=0)
        best = low.get(top, 0)
        if best > rival or not frontier:
            break
    return (
        top,
        witness[top][1] if top else None,
        best,
        rival,
        sum(frontier.values()),
        tuple(visited),
    )


def test_mass_and_sharp_bounds():
    inv = law.Inventory(
        ["aaa", "a", "ab", "b", "baa", "bab", "aba"],
        [b"a", b"b", b"ab", b"ba", b"aa", b"aaa"],
        (7, 9),
    )
    histories = [(), *[x for j in range(1, 4) for x in product(range(6), repeat=j)]]
    for seed in range(15):
        rng = np.random.default_rng(seed)
        data = {p: rng.integers(-3, 5, size=10) for p in histories}
        if seed == 0:
            data = {p: np.zeros(10) for p in histories}
        for steps in (0, 1, 2, 3, 4, 8, 16, 64):
            r = inv.decide(data.__getitem__, budget=steps)
            expected = independent(inv, data.__getitem__, steps)
            found = (
                None if r.name is None else r.name.encode(),
                r.witness,
                Fraction(r.lower, r.denominator),
                Fraction(r.rival, r.denominator),
                Fraction(r.remaining, r.denominator),
                r.visited,
            )
            assert found == expected
            assert (r.lower > r.rival) == r.certified
            assert not r.stable or r.certified
            assert not r.coarse or r.certified
            if r.certified:
                complete = independent(inv, data.__getitem__, 64)
                assert expected[0] == complete[0]


def test_highest_single_history_loses():
    # A complete 'b' history is the best single path but two spellings of 'aa' pass it.
    inv = law.Inventory(["aa", "b"], [b"a", b"b", b"aa"], (3, 4))

    def read(path):
        if not path:
            return np.log([0.35, 0.40, 0.25, 1e-10, 1e-10])
        if path == (0,):
            return np.array([2, -8, -9, -7, -8])
        return np.array([-9, -9, -9, 10, -8])

    result = inv.decide(read)
    assert result.name == "aa" and result.certified and result.stable
    assert result.witness == (0, 0, 3)
    assert 0.59 < result.lower / result.denominator < 0.61
    assert inv.decide(read, budget=1).name == "b"


def test_cover_can_save_a_visit_and_exact_ties():
    inv = law.Inventory(["a", "b", "c"], [b"a", b"b", b"c"], (3, 4))

    def read(path):
        if path:
            return np.array([-9, -9, -9, 10, -9])
        return np.log([0.4, 0.3, 0.3, 1e-6, 1e-6])

    r = inv.decide(read)
    assert r.certified and not r.coarse and r.visited == ((), (0,))
    tied = inv.decide(lambda _: np.zeros(5))
    assert not tied.certified and tied.name == "a" and tied.remaining == 0
    assert tied.lower == tied.rival and tied.witness == (0, 3)
    assert inv.decide(read, budget=0).name is None


def test_complete_vocab_and_long_aliases():
    n = 151643
    counts, total = law.weights(np.zeros(151936), n, (n, n + 2))
    assert int(counts.max()) == 2**44 + 1 and total == (2**44 + 1) * (n + 2)
    assert counts[-1] == counts[n + 1] == 0
    with pytest.raises(ArithmeticError):
        law.weights([math.nan, 1, 1], 1, (1, 2))
    with pytest.raises(ValueError):
        law.Inventory(["x"], [b"a"], (1, 2))
    with pytest.raises(ValueError):
        law.Inventory([], [], (0,))
