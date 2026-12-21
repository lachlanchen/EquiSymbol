"""Integer enclosures of Field margins for both actual observation formats.

The only floating point conversions before integer arithmetic are exact
power-of-two scalings of bounded dyadics and explicit binary16 rounding.
"""

from __future__ import annotations
from collections import Counter
import sys

import numpy as np

from . import audit, emit, study as d, train
from .study import c, model as f

X = 1 << 24
LIMIT = 1 << 56
FIX = 1 << 53
POWER = 18
PREC = 80
DELTA = PREC - 53


def exponential(gap, denominator):
    """Enclose FIX * exp(-gap/denominator) between two integers."""
    k = int(gap)
    assert k >= 0 and denominator > 0
    if k == 0:
        return FIX, FIX
    if k >= 60 * denominator:
        return 0, 1
    # 0<t<1. Alternating sums through t^3 and t^2, followed by
    # repeated squaring, all rounding directed outwards.
    b = denominator << POWER
    q = 6 * b**3
    p = q - 6 * k * b * b + 3 * k * k * b
    lo = ((p - k**3) << PREC) // q
    hi = ((p << PREC) + q - 1) // q
    for _ in range(POWER):
        lo = lo * lo >> PREC
        hi = (hi * hi + (1 << PREC) - 1) >> PREC
    return lo >> DELTA, (hi + (1 << DELTA) - 1) >> DELTA


def approximate(hw, raw, theta):
    """Approximate a real field by integer logits and bound two sources of error."""
    if raw.dtype != np.float32 or raw.ndim != 3 or raw.shape[0] != 2:
        raise ValueError("Two float32 measurements required")
    h, w = hw
    assert raw.shape[1] == h * w <= 384 and theta.shape == (2, raw.shape[2])
    assert np.isfinite(raw).all() and np.max(np.abs(raw)) <= 65504
    assert np.isfinite(theta).all() and np.max(np.abs(theta)) < 4096
    half = raw.astype(np.float16).astype(np.float64)
    x = ((half[1] - half[0]) * X).astype(np.int64)
    peak = np.max(np.abs(x), axis=0)
    # A float32 value and its nearest representable finite binary16
    # neighbour are within a factor two or one is zero. The difference
    # is exact here. Enclose each component separately before adding.
    eps = (
        np.ceil(np.max(np.abs(raw.astype(np.float64) - half), axis=1) * X)
        .astype(np.int64)
        .sum(0)
    )
    for exponent in range(30, -1, -1):
        factor = 1 << exponent
        a = np.rint(theta.astype(np.float64) * factor).astype(np.int64)
        head = abs(a[0]) + 2 * abs(a[1]) + 3
        # Summing as Python integers avoids overflow before the check.
        if sum(int(v) * int(z) for v, z in zip(head, peak, strict=True)) < LIMIT:
            break
    else:
        raise ArithmeticError("Out of range")
    logits = x @ a.T
    z = logits[:, 1].reshape(h, w)
    window = np.lib.stride_tricks.sliding_window_view
    local = window(np.pad(z, 1), (3, 3)).sum((2, 3))
    count = window(np.pad(np.ones_like(z), 1), (3, 3)).sum((2, 3))
    estimate = logits[:, 0].reshape(h, w) + z - local // count
    # Each coefficient was rounded by at most one scaled unit.
    # Floor division of the valid surround contributes at most one.
    calculation = 1 + 3 * sum(map(int, peak))
    change = sum(int(v) * int(u) for v, u in zip(head, eps, strict=True))
    return estimate, X * factor, calculation, change


def shield(estimate, denominator, radius, winner):
    """Enclose every possible rectangle. Smaller rectangles overlap the winner."""
    h, w = estimate.shape
    rh, rw = (h + 3) // 4, (w + 3) // 4
    i, j = winner
    assert 0 <= i <= h - rh and 0 <= j <= w - rw and radius >= 0 and h * w <= 384
    top = int(estimate.max())
    lower = np.empty((h, w), np.int64)
    upper = np.empty_like(lower)
    for u, v in np.ndindex(estimate.shape):
        k = top - int(estimate[u, v])
        lower[u, v] = exponential(k + 2 * radius, denominator)[0]
        upper[u, v] = exponential(k, denominator)[1]

    def metric(arr):
        return np.lib.stride_tricks.sliding_window_view(arr, (rh, rw)).sum((-1, -2))

    left = int(metric(lower)[i, j])
    comparison = metric(upper)
    comparison[i, j] = -1
    conservative = left > int(comparison.max())
    # One adverse field: common terms cancel. All winning sites are
    # simultaneously at their lower extreme, all others at their upper.
    mask = np.zeros_like(estimate, bool)
    mask[i : i + rh, j : j + rw] = True
    outside = metric(np.where(mask, 0, upper))
    common = metric(np.where(mask, lower, 0))
    opponents = outside + common
    opponents[i, j] = -1
    sharp = left > int(opponents.max())
    assert not conservative or sharp
    return conservative, sharp


def assess(archive, coef, display):
    h, w = archive["hw"]
    prediction = np.asarray(display["probability"])
    assert prediction.shape == (h, w)
    view = np.lib.stride_tricks.sliding_window_view(
        prediction, ((h + 3) // 4, (w + 3) // 4)
    )
    mass = view.sum((-1, -2))
    pos = tuple(map(int, np.unravel_index(mass.argmax(), mass.shape)))
    estimate, denominator, a, b = approximate((h, w), archive["observed"], coef)
    # These are certificates for the actual chosen position, checked
    # against both real laws with fixed weights.
    plain, exact = shield(estimate, denominator, a + b, pos)
    return dict(
        coarse=plain,
        overlap=exact,
        denominator=denominator,
        radius_numerator=a + b,
        arithmetic_numerator=a,
        conversion_numerator=b,
        radius=(a + b) / denominator,
    )


def study(two, eight, rule):
    name = "stability"
    start = d.begin(name, cuda=False)
    c.check(d.E / "stability.md", rule)
    pins = c.pins(
        [
            d.E / "stability.md",
            d.E / "margin-proof.json",
            d.E / "proof.json",
            d.R / "stability.py",
            d.R / "audit.py",
            d.M / "reading_field.py",
            "research/formal/InkMargin.lean",
            "research/formal/ReadingField.lean",
        ]
    )
    summary = {}
    for scale, seal in (("2b", two), ("8b", eight)):
        v = d.read(d.label(scale, "verified"), seal)
        released = d.read(d.label(scale, "emit"), v["emit"])
        assert released["fit"] == v["fit"]
        fit = d.read(d.label(scale, "fit"), v["fit"])
        table = f.parameters(
            c.check(train.filename(scale), fit["tables"]), scale, "cpu"
        )
        coefficient = table["field"].numpy()
        rows = audit.records(scale, released)
        events = []
        with (emit.location(scale) / emit.FILES[2]).open("rb") as tape:
            for i, row in enumerate(rows):
                archive = audit.read_tape(tape, row, scale)
                scored = assess(archive, coefficient, row["arms"]["field"]["region"])
                events.append(dict(index=i, **scored))
                if (i + 1) % 250 == 0:
                    print(scale, i + 1, flush=True)
            assert not tape.read(1) and len(events) == d.TEST_COUNT
        ledger = c.rows(d.HOME / ("stability-" + scale + ".jsonl.gz"), events)
        counts = Counter()
        for e in events:
            counts["coarse"] += int(e["coarse"])
            counts["overlap"] += int(e["overlap"])
        summary[scale] = dict(
            verified=seal,
            events=ledger,
            count=len(events),
            **counts,
            radius_quantiles=np.quantile(
                [z["radius"] for z in events], [0, 0.25, 0.5, 0.75, 1]
            ).tolist(),
        )
    print(summary, flush=True)
    d.publish(
        name,
        dict(plan=rule, results=summary),
        start,
        pins,
        *(d.E / (d.label(s, "verified") + ".json") for s in f.ORDER),
    )


if __name__ == "__main__":
    study(*sys.argv[1:])
