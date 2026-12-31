"""Pair training with a sharp bound on the cost of suppressing correct replies."""

from bisect import bisect_left
from collections import defaultdict
from fractions import Fraction
from math import lcm, isfinite
from research.paired_refusal import policy


def bracket(costs):
    """Return (worst cost, supporting threshold), in units of the input losses."""
    order = sorted(costs, reverse=True)
    if not order:
        raise ValueError("need a nonempty reference set")
    n = len(order)
    k = n // 2
    t = order[k]
    # Start at capacity on each strictly larger loss, then fill in ties,
    # with a half-capacity remainder on the middle item when n is odd.
    attained = 2 * sum(order[:k]) + (n % 2) * t
    dual = n * t + 2 * sum(max(0, r - t) for r in costs)
    if attained != dual:
        raise ArithmeticError("Primal and dual costs differ")
    return Fraction(attained, n), t


def certs(rows, floor, curve):
    base = defaultdict(list)
    for row in rows:
        if row.correct and not row.absent and row.score >= floor:
            base[row.passage].append(row.score)
    data = [sorted(v) for v in base.values()]
    scale = lcm(*(len(v) for v in data))
    peers = [(v, scale // len(v)) for v in data]
    n = len(data)
    for threshold, success in curve:
        # Each passage keeps its within-passage relative frequencies.
        counts = [bisect_left(pos, threshold) for pos, _ in peers]
        lost = [w * k for k, (_, w) in zip(counts, peers, strict=True)]
        if n:
            upper, eta = bracket(lost)
            upper /= scale
            avg = Fraction(sum(lost), n * scale)
            eta = Fraction(eta, scale)
        else:
            upper = eta = avg = Fraction()
        eligible = upper <= Fraction(1, 10) and (n > 0 or threshold == floor)
        yield (threshold, success, upper, avg, eta, sum(counts), eligible)


def fit(rows, floor):
    rows = list(rows)
    if not isfinite(floor) or not rows:
        raise ValueError("Invalid calibration")
    before, trace = policy.fit(rows, floor)
    assert policy.verify(rows, before, trace)
    ledger = list(certs(rows, floor, trace))
    # Ties keep the earlier candidate in increasing order.
    top = max((x for x in ledger if x[-1]), key=lambda x: x[1])
    h = [r for r in rows if r.correct and r.score >= floor]
    cut = top[0]
    prior = next(w for w in ledger if w[0] == before["cutoff"])
    assert floor <= cut <= before["cutoff"]
    assert all(
        a[2] <= b[2] and a[5] <= b[5] and a[0] < b[0]
        for a, b in zip(ledger, ledger[1:])
    )
    assert ledger[0][2] == 0 and top[5] == sum(r.score < cut for r in h)
    assert sum(1 for x in ledger if x[-1]) >= 1
    return dict(
        rows=len(rows),
        protected=len(h),
        passages=len({r.passage for r in h}),
        alternatives=len(trace),
        feasible=sum(int(x[-1]) for x in ledger),
        before=before["before"],
        baseline=before["initial"],
        unconstrained=before["cutoff"],
        previous_pair=before["after"],
        previous_max_cost=float(prior[2]),
        previous_lost=prior[5],
        cutoff=cut,
        reward=float(top[1]),
        withdrawn=top[5],
        mean_cost=float(top[3]),
        threshold=str(top[4]),
        sharp_cost=str(top[2]),
        max_cost=float(top[2]),
    ), ledger


def record(data):
    t, reward, sharp, avg, eta, lost, ok = data
    return [t, str(reward), str(sharp), str(avg), str(eta), lost, ok]
