import pytest
from research.ink_prediction import tenths as t


def test_order_independent_ties():
    rec = dict(
        usable=True,
        matched=3,
        primary=0.9,
        mmf=0.9,
        stop="close",
        blank=False,
        unreadable=False,
        decisions=1,
        glyphs=2,
        visible="q",
    )
    low = dict(rec, primary=0.8999999999999998, mmf=0.8999999999999998)
    assert t.consensus(low) == t.consensus(rec) == 9
    assert t.consensus(dict(rec, usable=False, primary=0)) == 0
    with pytest.raises(ValueError):
        t.consensus(dict(low, matched=4))
    rows = [
        dict(
            photo="a",
            scores={
                a: {v: rec if a == "ink" else low for v in t.s.MODES} for a in t.s.ARMS
            },
        )
    ]
    before = t.a.summary(rows)
    after, changes = t.correct(rows, before)
    k = "ink-shuffle/photograph"
    assert changes[k] == dict(wins_to_ties=1, losses_to_ties=0)
    assert after["paired"][k]["ties"] == 1
    assert rows[0]["scores"]["original"]["typed"]["mmf"] == low["mmf"]
    assert before["paired"][k]["mean"] > after["paired"][k]["mean"] == 0


def test_all_orders_of_ten_votes():
    from itertools import product

    for ballots in product((0, 1), repeat=10):
        n = sum(ballots)
        value = sum(min(1.0, (n - v) / 3) for v in ballots) / 10
        assert t.consensus(
            dict(matched=n, usable=True, mmf=value, primary=value)
        ) == min(10, n * 3)
