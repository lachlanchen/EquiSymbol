"""Small exhaustive, grouped and roundoff cases with independent page sums."""

import itertools
import math
import numpy as np
import pytest
from equisymbol import page_effect as p, sweep_attention as m


def item(peak=1.0, weight=0.001, size=10):
    return m.Sheet(
        size,
        1,
        0,
        1,
        math.log(peak),
        math.log(peak + 0.4),
        (math.log(weight),) + (-100.0,) * 7,
    )


def agree(sheets, groups):
    runs = p.remove(sheets, groups)
    full = m.choose(sheets, [w.size for w in sheets])
    assert math.fsum(r.quotation_mass for r in runs) + full.bank_mass == pytest.approx(
        1, abs=1.0e-10
    )
    for d, ref in zip(runs, p.separate(sheets, groups), strict=True):
        a, b = d.result, ref.result
        assert d.page == ref.page
        if b is None:
            assert a is None and len(runs) == 1
            continue
        assert a.identity == b.identity
        for k in ["probability", "bank_mass", "log_partition"]:
            assert abs(getattr(a, k) - getattr(b, k)) < 1e-9
        if a.word is None:
            assert groups[a.field] != d.page
        assert not any(
            np.isnan(v) for v in [a.bank_mass, a.log_partition, a.probability]
        )
    return runs


def test_partition():
    for n in range(1, 6):
        items = [item(2 * (i + 1), 0.61 * i, 3 + i) if i else item() for i in range(n)]
        for boundaries in itertools.product((0, 1), repeat=n - 1):
            groups = np.cumsum([1, *boundaries]).tolist()
            agree(items, groups)
    for bad in ([], [2, 1], [1, False], [0, 1], [3.0, 3], [1, 2, 3]):
        with pytest.raises(ValueError):
            p.remove([item(), item()], bad)


def test_deleting_a_page_can_make_a_learned_word_lose():
    # The high-scoring quotation in the first field survives losing field 3.
    v = [item(5, 1), item(4, 3), item(1, 2)]
    assert m.choose(v, [10] * 3).word == 0
    out = agree(v, [1, 2, 3])
    assert out[-1].result.field == 0
    assert out[0].result.word == 0
    assert not any(v.fallback for v in out)


def test_tie_and_lost_precision():
    # Removing the huge middle summand must preserve both finite neighbours.
    v = [item(), item(1e200), item()]
    d = agree(v, [2, 3, 8])[1]
    assert d.fallback and d.result.field == 0
    d = agree([item(), item(1e200), item(1 + 1e-12)], [2, 3, 8])[1]
    assert d.fallback and d.result.field == 2
    d = agree([item(9), item(1, 0.4), item(1 - 1e-11, 0.4)], [1, 2, 3])[0]
    assert d.fallback
    d = agree([item(1, 0.75), item(1, 0.25), item(1e80)], [1, 2, 3])[2]
    assert d.fallback


def test_variable_width():
    g = np.random.default_rng(145)
    for n in [2, 3, 8, 16, 69, 250]:
        rows = []
        for i in range(n):
            scores = g.normal(size=10) * 35
            rows.append(
                m.Sheet(
                    int(g.integers(8, 4096)),
                    1,
                    2,
                    5,
                    float(scores[0]),
                    float(np.logaddexp(*scores[:2])),
                    tuple(float(x) for x in scores[2:]),
                )
            )
        groups = (1 + (np.arange(n) // 4)).tolist()
        agree(rows, groups)
