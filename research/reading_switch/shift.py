"""Exact certificates for changes in the relative frequencies of workloads."""

from fractions import Fraction
from itertools import product


def shares(keys, size, benefit):
    if (
        not keys
        or len(set(keys)) != len(keys)
        or len(keys) != len(size)
        or len(keys) != len(benefit)
    ):
        raise ValueError("Supply distinct workload labels, counts and net gains")
    if any(
        not isinstance(n, int) or isinstance(n, bool) or n <= 0 for n in size
    ) or any(not isinstance(g, int) or isinstance(g, bool) for g in benefit):
        raise ValueError("Positive sizes and signed integer totals required")
    n = sum(size)
    return [Fraction(v, n) for v in size], [
        Fraction(g, k) for g, k in zip(benefit, size, strict=True)
    ]


def mean(w, d):
    return sum(x * y for x, y in zip(w, d, strict=True))


def move(w, v):
    return sum(max(x - y, 0) for x, y in zip(w, v, strict=True))


def bound(w, d, a, e):
    m = min(d)
    return mean(w, [min(y, m + a) for y in d]) - a * e


def witness(w, d, limit, *, stop=False):
    """Shift to the worst workload. Verify the matching lower bound exactly."""
    if not isinstance(limit, Fraction) or not 0 <= limit <= 1:
        raise ValueError("Use an exact probability")
    low = min(d)
    gap = mean(w, d)
    short = limit
    v = w.copy()
    dest = d.index(low)
    for ix in sorted(range(len(w)), key=d.__getitem__, reverse=True):
        a = d[ix] - low
        if a == 0 or short == 0 or (stop and gap <= 0):
            break
        chunk = min(short, w[ix])
        if stop:
            chunk = min(gap / a, chunk)
        v[ix] -= chunk
        v[dest] += chunk
        gap -= a * chunk
        short -= chunk
    used = move(w, v)
    radius = used if stop else limit
    slopes = sorted({value - low for value in d}, reverse=True)
    hits = [a for a in slopes if bound(w, d, a, radius) == gap]
    if not (
        0 <= used <= radius <= 1
        and all(x >= 0 for x in v)
        and sum(v) == 1
        and mean(v, d) == gap
        and hits
    ):
        raise ArithmeticError("Missing sharp witness")
    if stop and not (used == 0 or (gap == 0 and hits[0] > 0)):
        raise ArithmeticError("No positive certificate for the boundary")
    return dict(
        tv=str(used),
        budget=str(radius),
        after=list(map(str, v)),
        gap=str(gap),
        slope=str(hits[0]),
    )


def certificate(labels, counts, gains):
    w, d = shares(labels, counts, gains)
    gap = mean(w, d)
    if gap <= 0:
        status = "not_strict"
    elif min(d) > 0:
        status = "every_mixture"
    else:
        status = "boundary"
    return dict(
        groups=list(labels),
        counts=list(counts),
        net=list(gains),
        shares=list(map(str, w)),
        gaps=list(map(str, d)),
        gap=str(gap),
        status=status,
        first_tie=witness(w, d, Fraction(1), stop=True)
        if status == "boundary"
        else None,
        shifts=[witness(w, d, Fraction(e, 100)) for e in (0, 5, 10, 25, 100)],
    )


def integers(k, n):
    for terms in product(range(n + 1), repeat=k - 1):
        if sum(terms) <= n:
            yield (*terms, n - sum(terms))


def check():
    """Compare all integer transfers on a common grid, including ties."""
    records = 0
    for n in range(3, 9):
        for counts in integers(3, n):
            if 0 in counts:
                continue
            for g in product((-1, 0, 1), repeat=3):
                w, d = shares(list("abc"), counts, g)
                grid = [[Fraction(v, n) for v in p] for p in integers(3, n)]
                outcomes = [(move(w, v), mean(v, d)) for v in grid]
                for j in range(n + 1):
                    delta = Fraction(j, n)
                    expected = min(gap for x, gap in outcomes if x <= delta)
                    if Fraction(witness(w, d, delta)["gap"]) != expected:
                        raise ArithmeticError("Transfer mismatch")
                    records += 1
                if mean(w, d) > 0 >= min(d):
                    first = witness(w, d, Fraction(1), stop=True)
                    assert all(
                        gap > 0 for t, gap in outcomes if t < Fraction(first["tv"])
                    )
    return records


if __name__ == "__main__":
    print("instances", check())
