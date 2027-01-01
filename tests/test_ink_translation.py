"""Purely synthetic training and mark-path unit checks."""

import math
import random
import itertools

import numpy as np
import pytest

from equisymbol.ink_translation import addresses as a
from research.ink_translation import course


def vocabulary():
    entries = [[[k], -4.0, i] for i, k in enumerate(range(32, 127))]
    extra = [b" A", b" B", b"ABA", b"AB", b"BA", b"BB", b" AAB"]
    return a.Runs(
        entries
        + [[list(word), -4.0 - (j % 3), 100 + j] for j, word in enumerate(extra)]
    )


def test_run_dynamic_program():
    model = vocabulary()
    weight = {
        n + 4: (-4 if n < 95 else -4 - (n - 95) % 3) for n in range(len(model.alphabet))
    }

    def maximum(word):
        if not word:
            return 0.0
        return max(
            weight[i + 4] + maximum(word[len(x) :])
            for i, x in enumerate(model.alphabet)
            if word.startswith(x)
        )

    for width in range(1, 7):
        for choices in itertools.product((65, 66), repeat=width):
            x = bytes(choices)
            keys, spans = model.encode(x)
            assert len(keys) == len(spans)
            assert model.unpack(keys) == x
            assert sum(weight[k] for k in keys[1:-1]) == maximum(b" " + x)
    assert model.unpack(model.encode(b"A B\x7fA")[0]) == b"A B\x7fA"
    with pytest.raises(ValueError):
        model.encode(b" ")


def test_alignment_requires_actual_overlap():
    q = vocabulary()
    region = 0
    for z in (b"ABA BAB", b"AB\x7f BAB", b"A\x7fA \x7f\x7fB"):
        keys, spans = q.encode(z)
        for j in range(len(z)):
            if z[j] == 32:
                continue
            i, k = course.shared(spans, j, j + 1)
            assert k == i + 1
            assert spans[i][0] <= j < spans[i][1] and keys[i] >= 3
            region += 1
    assert region == 18
    assert course.shared([(-1, -1), (0, 0), (0, 3), (3, 4), (4, 4)], 0, 3) == (2, 3)


def test_damage_is_visible():
    r = random.Random(765)
    n = [[i % 94 + 33] * 4 for i in range(1, 95)]
    signals = set()
    for _ in range(64):
        x = b"ABC DEF"
        y, i, j, s = course.damage(x, n, r)
        signals.add(s)
        assert y[i] != x[i] and y[:i] == x[:i] and y[j:] == x[j:] and y[3] == 32
        assert a.LOST not in y if s else a.LOST in y
    assert signals == {0, 1}


def test_exact_course():
    arr = np.zeros(2305, course.DTYPE)
    sizes = np.random.default_rng(1728)
    arr["meta"][:, :2] = sizes.integers(3, 97, (len(arr), 2))
    arr["meta"][:, 2] = sizes.integers(3, 114, len(arr))
    order, plan = course.schedule(arr)
    assert plan["calibration"] == [0, 1024, 2048]
    touched = np.zeros((len(arr), 3), np.int32)
    for e, i, k, s, t in plan["batches"]:
        group = order[i : i + k]
        assert k * max(s, t) <= course.LIMIT
        assert np.all(arr["meta"][group, :2] <= s) and np.all(
            arr["meta"][group, 2] <= t
        )
        touched[group, e] += 1
    touched[::1024] = 1
    assert np.all(touched == 1)
    assert math.prod(arr["meta"].shape) == len(arr) * 12
