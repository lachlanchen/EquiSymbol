"""A changed packet need not name either paragraph. Blocked calls have no bit score."""

from itertools import product
import pytest

from research.carried_answer.crossing import transfer, paired, totals


def row(x="alpha", y="beta", first=1, *, calls=(True, True), tokens=None):
    out = transfer(
        labels=("alpha", "beta"),
        intact=x,
        exchange=y,
        first=first,
        called=calls,
        tokens=tokens or (x or None, y or None),
    )
    return dict(**out, both=first * out["via"])


def test_answers_follow_the_strip_or_the_question():
    correct = row()
    steady = row(y="alpha")
    missed = row(x="gamma")
    assert paired(correct, correct)["strict"] == 1
    assert paired(correct, steady)["joint"] == 1
    assert paired(correct, steady)["follows"] == 0
    assert paired(steady, steady)["fixed"] == 1
    assert missed["complete_donor"] == 1 and missed["own_follow"] == 0
    flawed = paired(correct, row(first=0))
    assert flawed["follows"] and not flawed["strict"] and not flawed["joint"]


def test_a_change_can_disappear_when_graded():
    unseen = row("unknown", "other")
    both = row("alpha", "alpha", tokens=("picture", "other"))
    for r in (unseen, both):
        assert r["fine"] == 1 and r["coarse"] == 0
    assert unseen["unrecognized_after"] and both["own_fixed"]


def test_failed_transfer_and_decline_are_distinct():
    left = row("", "beta", calls=(False, True))
    right = row("", "beta")
    assert left["changed"] == 1 and left["fine"] == left["complete"] == 0
    assert right["changed"] == right["fine"] == right["coarse"] == 1
    assert left["blocked"] and not left["declined"] and right["declined"]
    with pytest.raises(ValueError):
        row("alpha", "beta", calls=(False, True))
    with pytest.raises(AssertionError):
        row(tokens=("x", "x"))


def test_all_two_by_two_tables():
    words = ("", "alpha", "beta", "neither")
    combos = list(product(words, repeat=2))
    pairs = []
    for x, y in product(combos, repeat=2):
        a, b = row(*x), row(*y)
        p = paired(a, b)
        assert p["joint"] == int(x[0] == y[0] == "alpha")
        assert p["fixed"] == int(x == y == ("alpha", "alpha"))
        assert p["strict"] == int(x == y == ("alpha", "beta"))
        pairs.append(p)
    assert totals(pairs) == dict(
        n=256, first=256, via=16, joint=16, complete=256, follows=1, fixed=1, strict=1
    )
