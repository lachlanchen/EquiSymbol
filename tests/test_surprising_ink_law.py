"""Enumerate all complete clean lines instead of assuming compatible local predictions."""

from fractions import Fraction as Q
from itertools import product


def test_exact_edit_law():
    A = range(3)
    all_lines = list(product(A, repeat=4))
    w = {v: 1 + (i * 3 + i * i * 4) % 37 for i, v in enumerate(all_lines)}
    p = {v: Q(n, sum(w.values())) for v, n in w.items()}

    # Conflicting non-symmetric substitution channels and non-uniform site prior.
    def chance(observation, truth):
        if truth == observation:
            return Q(0)
        return Q(2 if (truth + 1) % 3 == observation else 1, 3)

    rho = [Q(i, 20) for i in range(1, 5)]
    for line in all_lines:
        masses = {None: p[line] / 2}
        for i, r in enumerate(rho):
            marginal = {j: p[line[:i] + (j,) + line[i + 1 :]] for j in A}
            prob = {j: value / sum(marginal.values()) for j, value in marginal.items()}
            x = line[i]
            pieces = []
            for y in A:
                exact = r * chance(x, y) * marginal[y]
                relative = r * chance(x, y) * prob[y] / prob[x]
                assert exact / p[line] == relative
                pieces.append(r * Q(1, 3) * prob[y] / prob[x])
                masses[(i, y)] = exact
            assert sum(pieces) == r / 3 / prob[x]
        assert sum(a / sum(masses.values()) for a in masses.values()) == 1
