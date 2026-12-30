"""Exhaustive string fixtures and a dense, direct interval normalizer."""

import itertools
import math

import numpy as np
import pytest
from equisymbol import sweep_attention as gaze
from equisymbol import turn_reader as old, window_reader as words


def direct(query, pages, counts):
    marks = []
    starts = []
    prior = np.array(counts, dtype=np.float64)
    prior /= prior.sum()
    for i in range(len(query)):
        length = 0
        occ = np.zeros(len(pages))
        for j in range(i + 1, len(query) + 1):
            term = query[i:j]
            count = np.asarray(
                [
                    sum(p[k : k + len(term)] == term for k in range(len(p)))
                    for p in pages
                ]
            )
            if count.sum() == 0:
                break
            length = len(term)
            occ = count
        marks.append(length)
        starts.append(occ)
        if length:
            prior += length**2 * occ / occ.sum()
    return (
        marks,
        np.asarray(starts).reshape(len(query), len(pages)),
        prior / prior.sum(),
    )


def test_all_pairs():
    def every(limit):
        return [
            "".join(v)
            for n in range(limit + 1)
            for v in itertools.product("明月", repeat=n)
        ]

    for doc in itertools.product(every(2), repeat=2):
        for q in every(4):
            n = [len(p) + 2 for p in doc]
            got = gaze.matching(q, doc, n)
            r, v, p = direct(q, doc, n)
            assert r == got.length.tolist()
            np.testing.assert_array_equal(got.starts, v)
            np.testing.assert_allclose(got.weights, p, atol=1e-14, rtol=0)


def test_repeats_and_limits():
    j = gaze.matching("AAA", ["AAAA", "AA", "AA"], [4, 2, 2])
    assert j.starts.tolist() == [[2, 0, 0], [3, 1, 1], [4, 2, 2]]
    assert gaze.matching("AB", ["A", "B"], [1, 1]).length.tolist() == [1, 1]
    assert gaze.matching("B", ["A", "C"], [1, 1]).ranked() == [0, 1]
    assert gaze.matching("x" * 256, ["x" * 4096], [4096]).length[0] == 256
    with pytest.raises(ValueError):
        gaze.matching("x" * 257, ["x" * 4096], [4096])
    with pytest.raises(ValueError):
        gaze.matching("x", ["xx"], [1])
    with pytest.raises(ValueError):
        gaze.weights([1], [0], np.ones((1, 1), int))


def random_sheet(n, q, rng):
    plan = words.windows(n, q)
    rows = []
    actions = []
    bank = np.zeros(8)
    for win in plan:
        h = rng.normal(0, 2, size=old.EXTRAS)
        h[1:9] -= 7
        position = []
        pri = (win.stop - win.first) / n
        bank += pri * np.exp(h[1:9])
        for a in range(win.first, win.stop):
            raw = rng.normal(0, 3, size=min(win.end - a, words.INTERVAL))
            position.append([0, np.logaddexp.reduce(raw), raw.max(), raw.argmax()])
            for k, value in enumerate(raw):
                actions.append((a, a + k + 1, pri * math.exp(h[0] + value)))
        rows.append((h, np.asarray(position)))
    result = gaze.summarize(plan, rows)
    single = gaze.choose([result], [1])
    base = old.decision(plan, rows)
    assert (single.start, single.end, single.word) == (base.left, base.right, base.word)
    assert abs(single.probability - base.probability) < 1e-12
    assert abs(single.log_partition - base.log_partition) < 1e-12
    return result, actions, bank


def test_partition_and_order():
    rng = np.random.default_rng(90)
    sheets = [random_sheet(n, 22, rng) for n in (2, 8, 12, 642, 1372)]
    pi = np.asarray([0.04, 0.57, 0.11, 0.23, 0.05])
    for sel in ([1], [2, 0, 3], [3, 0, 4, 2, 1]):
        action = gaze.choose([p for p, a, b in sheets], pi, sel)
        dense = {}
        bank = np.zeros(8)
        for i in sorted(sel):
            z = pi[i] / pi[list(sel)].sum()
            for a, b, val in sheets[i][1]:
                dense[i, a, b, None] = val * z
            bank += sheets[i][2] * z
        for i, b in enumerate(bank):
            dense[None, None, None, i] = b
        whole = math.fsum(dense.values())
        winner = max(dense, key=dense.get)
        assert (action.page, action.start, action.end, action.word) == winner
        assert abs(action.log_partition - math.log(whole)) < 1e-12
        assert abs(action.bank_mass - bank.sum() / whole) < 1e-12
        assert abs(action.probability - max(dense.values()) / whole) < 1e-12


def test_pool_word_and_preserve_address_ties():
    def make(word, p=1.0):
        return gaze.Sheet(
            1, 1, 0, 1, math.log(p), math.log(p), (math.log(word),) + (-30.0,) * 7
        )

    # Same learned alternative loses on either local page and wins on the book.
    r = make(0.6)
    assert gaze.choose([r], [1]).word is None
    whole = gaze.choose([r, r], [1, 1])
    assert whole.word == 0 and abs(whole.probability - 6 / 16) < 1e-11
    t = make(0.1)
    assert gaze.choose([t, t], [0.5, 0.5], [1, 0]).page == 0
    assert gaze.choose([make(1.0)], [1]).word is None
    with pytest.raises(ValueError):
        gaze.choose([t], [1], [0, 0])
    with pytest.raises(ValueError):
        gaze.choose([t], [0])
