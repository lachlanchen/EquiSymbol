from fractions import Fraction
from itertools import product, combinations_with_replacement
import pytest
from research.paired_refusal.policy import Proposal
from research.retained_answers.policy import bracket, fit, record


def test_primal_dual_including_ties_and_odd_population():
    total = 0
    for n in range(1, 7):
        corners = [q for q in product(range(3), repeat=n) if sum(q) == n]
        for z in combinations_with_replacement(
            [0, Fraction(1, 3), Fraction(3, 4), 1], n
        ):
            p, t = bracket(z)
            wrong = max(Fraction(sum(a * b for a, b in zip(w, z)), n) for w in corners)
            assert p == wrong
            assert t in z
            assert p == min(
                eta + Fraction(2, n) * sum(max(0, u - eta) for u in z) for eta in set(z)
            )
            total += 1
    assert total == 209
    with pytest.raises(ValueError):
        bracket([])


def test_boundary_and_changes_at_strict_cuts():
    # At most one of twenty full losses. A high-fidelity reply at a tie survives.
    rows = []
    for j in range(20):
        rows.extend(
            [
                Proposal(str(j), float(j), True, False),
                Proposal(str(j), float(j) - 0.5, False, True),
            ]
        )
    rows.extend([Proposal("19", 2.0, False, True)] * 60)
    summary, table = fit(rows, -1)
    assert summary["withdrawn"] <= 1
    assert all(d <= Fraction(1, 10) for _, _, d, *_, on in table if on)
    assert any(d == Fraction(1, 10) and on for _, _, d, *_, on in table)
    assert sum(record(w)[5] > 1 and record(w)[6] for w in table) == 0


def test_constraints_can_change_the_best_rule():
    rows = [
        Proposal("a", 0.0, True, False),
        Proposal("b", 10.0, True, False),
        Proposal("b", 1.0, False, True),
    ]
    out, ledger = fit(rows, -0.5)
    assert out["cutoff"] == -0.5 and out["unconstrained"] > 1.0
    assert out["withdrawn"] == 0 and out["previous_lost"] == 1
    assert out["max_cost"] == 0 and out["previous_max_cost"] == 1.0
    assert len(ledger) == 3


def test_fractional_cost_empty_and_unseen():
    rows = [Proposal("a", 0.0, True, False)] * 8 + [Proposal("a", 1.0, True, False)] * 2
    summary, trace = fit(rows, 0.0)
    assert trace[1][2] == Fraction(4, 5)
    assert summary["baseline"] == summary["cutoff"]
    assert fit([Proposal("a", 0.0, False, True)], -1.0)[0]["cutoff"] == -1.0
    with pytest.raises(ValueError):
        fit([], 0.0)


def test_exact_supporting_threshold_on_a_full_sweep():
    from research.retained_answers.fit import independent

    rows = []
    for j in range(53):
        tag = str(j)
        for u in range(1 + (j % 5)):
            rows.append(Proposal(tag, (j / 53.0) - (u * 0.01), True, False))
        rows.append(Proposal(tag, (j / 100.0) - 0.2, False, True))
    out, table = fit(rows, -0.45)
    independent(rows, out, table)
    assert 0 < out["withdrawn"] < out["previous_lost"]
    assert out["baseline"] < out["cutoff"] < out["unconstrained"]
    assert out["max_cost"] <= 0.1 < out["previous_max_cost"]
    assert out["reward"] > out["before"]
    row = table[1]
    table[1] = (*row[:2], row[2] + 1, *row[3:])
    with pytest.raises(AssertionError):
        independent(rows, out, table)
