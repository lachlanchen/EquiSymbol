"""Small, deliberately unequal document groups. Check exact policies and clocks."""

from itertools import product
import numpy as np
import pytest
from . import result as a


def question(i, good, p, usable=True):
    return dict(
        camera="scan" if usable else "lines",
        stop="interval",
        status="ok",
        index=i,
        document="b" if i > 0 else "a",
        values=dict(mass=0.0, site=0.0, ink=p),
        exact=good,
    )


def test_weighted_draws_exact_boundaries_and_empty():
    rows = [
        question(4, 1, 0.8),
        question(2, 0, 0.8),
        question(0, 1, 0.0, False),
        question(3, 1, 0.7),
        question(1, 0, 0.4),
    ]
    actual = a.selection(rows, 1000)
    p = actual["policies"]
    assert p["ink.0.8"] == dict(offered=2, correct=1, wrong=1, reviewed=3, points=-3)
    assert p["always"]["offered"] == 5 and p["always"]["points"] == -5
    assert p["ink.fifth"]["offered"] == 1 and p["ink.fifth"]["correct"] == 0
    v = actual["estimates"]
    assert v["accuracy.review"] == dict(
        mean=None, ci=[None, None], undefined_draws=1000
    )
    assert 100 < v["accuracy.ink.0.8"]["undefined_draws"] < 400
    assert v["accuracy.ink.0.8"]["ci"] == [0.5, 0.5]
    assert v["utility.ink.0.8"]["ci"] == [-0.75, 0.0]
    assert v["loss.site"]["mean"] == 0.6 and v["scanloss.site"]["mean"] == 0.5
    assert v["loss.ink"]["mean"] == pytest.approx((0.04 + 0.64 + 1 + 0.09 + 0.16) / 5)
    assert v["loss.site-ink"]["mean"] == pytest.approx(0.6 - v["loss.ink"]["mean"])
    assert a.selection(rows[::-1], 1000)["policies"] == p


def test_draws_are_identical_to_explicit_document_resampling():
    values = np.arange(13, dtype=float)
    docs = [str(i) for i in [4, 2, 1, 3, 2, 1, 1, 4, 1, 1, 4, 4, 4]]
    ratio = a.reduce(docs, dict(t=values, n=np.ones(13)), dict(test=("t", "n")), 661)[
        "test"
    ]
    unique = sorted(set(docs))
    rng = np.random.default_rng(a.SEED)
    means = [
        np.mean(
            [values[i] for j in chosen for i, d in enumerate(docs) if d == unique[j]]
        )
        for chosen in rng.integers(0, len(unique), size=(661, len(unique)))
    ]
    assert ratio["mean"] == 6
    assert ratio["ci"] == pytest.approx(np.quantile(means, [0.025, 0.975]))


def test_three_sweeps_charged_per_document():
    timed = []
    for sweep, order in product(range(3), range(4)):
        offered = int(order < 2)
        timed.append(
            dict(
                document=str(order),
                timing=order,
                sweep=sweep,
                offered=offered,
                native=offered,
                large=1,
                composed=1,
                native_ns=2_000_000,
                large_ns=10_000_000,
                composed_ns=2_000_000 if offered else 12_000_000,
                additional_ns=500_000,
            )
        )
    r = a.combine(timed, 500)
    assert r["sweeps"][0]["composed_ns"] == 28_000_000
    assert r["effects"]["ms_saved"]["mean"] == 3
    assert r["effects"]["ms_saved_with_overhead"]["mean"] == 2.5
    assert r["effects"]["exact_change"]["ci"] == [0.0, 0.0]
    assert r["effects"]["ms_saved"]["ci"] == [-2.0, 8.0]
    assert not r["worth_live"]
    with pytest.raises(AssertionError):
        a.combine(timed[1:], 3)
