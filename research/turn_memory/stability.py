"""Compute spatial sensitivity on frozen turn scores, without rerunning the reader."""

from collections import Counter
from zipfile import ZipFile
import sys

import numpy as np

from equisymbol import turn_attention as net
from . import study as s, seal, grade
from .study import c

PLAN = "e1c59ca8bd4288bf01aa64652725522fa9bae285ed0cbaa8d954040847b5595d"
MINDIFF = 1e-8
BREAK = np.array(net.BREAKS)
COUNT = net.WORDS
ROWS = "sensitivity.jsonl.gz"


def relative(w, k, anchor, n):
    """Log point scores and their leftmost actual positions, with clipped edges."""
    cut = (anchor[:, None] + BREAK).clip(0, n)
    lens = np.diff(cut, axis=1, prepend=0, append=n)
    base = np.exp(k)
    normal = np.log((base * lens).sum(1) / n)
    return w[:, None] + k - normal[:, None], lens


def observed(values, widths, p):
    """Integrate coefficients directly. No use of an archived position multiplier."""
    ix = widths.cumsum(1)
    cdf = np.cumsum(p, dtype=float)
    cdf[-1] = 1.0
    cdf = np.append(cdf, 0.0)
    mass = np.diff(cdf[ix - 1], axis=1, prepend=0.0)
    assert mass.min() > -2e-12
    pivot = values.max(1)
    return pivot + np.log((mass * np.exp(values - pivot[:, None])).sum(1))


def all_pairs(offer, anchor, n, first):
    """Compare each challenger on the union of its breaks and the winner's.

    Some positions coincide. Testing them repeatedly preserves exact extremes.
    Row 0 belongs to the first mark. A bank row has all coefficients equal.
    """
    count = len(offer)
    breaks = (anchor[:, None] + BREAK).clip(0, n - 1)
    # One start at zero and the 13 breakpoints from either kernel.
    left = np.concatenate([np.zeros((count, 1), dtype=int), breaks], 1)
    right = breaks[first]
    aligned = np.searchsorted(BREAK, left - anchor[first], side="right")
    aligned2 = np.searchsorted(BREAK, right[None, :] - anchor[:, None], side="right")
    # Clipped cuts can coincide at 0 or n-1, so gather by the actual position.
    own = np.searchsorted(BREAK, left - anchor[:, None], side="right")
    j = np.searchsorted(BREAK, right - anchor[first], side="right")
    index = np.arange(count)[:, None]
    a = offer[first, aligned]
    b = offer[index, own]
    u = offer[first, j]
    v = offer[index, aligned2]
    gap = np.concatenate((a - b, u[None, :] - v), axis=1)
    smallest = gap.min(1)
    smallest[first] = np.inf
    runner = int(smallest.argmin())
    m = int(gap[runner].argmin())
    site = int(left[runner, m] if m < left.shape[1] else right[m - left.shape[1]])
    # The caller scales every score by the same positive normalization.
    aa = np.exp(a) - np.exp(b)
    bb = np.exp(u)[None, :] - np.exp(v)
    scale = np.maximum(aa.max(1), bb.max(1)) - np.minimum(aa.min(1), bb.min(1))
    return runner, site, smallest, scale


def evaluate(w, k, pre, at, winner):
    n = len(pre)
    assert w.shape == at.shape == (n + COUNT,) and k.shape == (len(w), net.SLOTS)
    assert np.isfinite(w).all() and np.isfinite(k).all() and np.isfinite(at).all()
    assert abs(pre.sum() - 1) < 1e-9 and np.all(pre >= 0) and not k[n:].any()
    assert winner == at.argmax()
    anchor = np.r_[np.arange(n), np.zeros(COUNT, int)]
    coeff, widths = relative(w, k, anchor, n)
    computed = observed(coeff, widths, pre)
    error = float(abs(computed - at).max())
    assert error < 1e-7
    active = np.argsort(-at, kind="stable")
    assert active[0] == winner
    leader = int(active[1])
    rival, site, lo, osc = all_pairs(coeff - at[winner], anchor, n, winner)
    margin = float(lo[rival])
    # Confirm the most severe counterexample with an independent weighted
    # sum and the exact bucket convention. This calculation uses no softmax.
    bucket = np.searchsorted(BREAK, site - anchor, side="right")

    def value(i):
        z = np.exp(k[i])
        ii = np.searchsorted(BREAK, np.arange(n) - anchor[i], side="right")
        return w[i] + k[i, bucket[i]] - np.log(z[ii].mean())

    actual = float(value(winner) - value(rival))
    assert abs(margin - actual) < 1e-10
    category = (
        "invariant"
        if margin > MINDIFF
        else "sensitive"
        if margin < -MINDIFF
        else "border"
    )
    if category == "sensitive":
        assert actual < 0
    # Treat gaps within the registered band as unresolved. Use only
    # strictly positive bounds with clipped scores and an outward guard.
    gaps = at[winner] - at
    dist = np.maximum(0.0, -np.expm1(-np.maximum(gaps - MINDIFF, 0.0)))
    bound = dist / (osc + MINDIFF)
    bound[lo > MINDIFF] = 1.0
    radius = float(np.clip(bound.min(), 0.0, 1.0))
    return dict(
        center=int(winner),
        second=leader,
        worst=rival,
        position=site,
        log_gap=float(gaps[leader]),
        min_log_gap=margin,
        variation=radius,
        category=category,
        error=error,
    )


def active(r, n):
    return r["start"] if r["word"] is None else n + r["word"]


def audit(posterior, r, neutral, read):
    n = r["n"]
    head = []
    coord = []
    view = []
    for j, (h, u) in enumerate(r["views"]):
        head.append(np.frombuffer(read(h), "<f4"))
        coord.append(np.frombuffer(read(u), "<f4").reshape(-1, 4))
        view.extend([j] * len(coord[-1]))
    count = np.array(list(map(len, coord)))
    owner = np.array(view)
    logits = np.array(head, dtype=float)
    top = np.vstack(coord).astype(float)
    weighting = np.log(count / n)
    value = (weighting + logits[:, 0])[owner] + top[:, 2]
    bank = np.logaddexp.reduce(logits[:, 1 : 1 + COUNT] + weighting[:, None], axis=0)
    w = np.r_[value, bank]
    k = np.vstack((logits[owner, 1 + COUNT :], np.zeros((COUNT, net.SLOTS))))
    base = int(w.argmax())
    assert base == active(neutral, n)
    best = active(r, n)
    for i, d in ((base, neutral), (best, r)):
        if i < n:
            assert d["stop"] == i + 1 + top[i, 3]
    change = np.frombuffer(read(r["trace"]), "<f8").reshape(2, n)[1]
    at = np.r_[value + change, bank]
    out = evaluate(w, k, posterior, at, best)
    moved = base != best
    assert not (moved and out["category"] == "invariant")
    return out | dict(
        neutral=base, moved=moved, visible=r["display"] != neutral["display"]
    )


def observations(run, table):
    address = {
        (r["index"], r["turn"], r["mode"]): r["f1"]
        for r in table
        if r["arm"] == "motion" and r["mode"] in ("neutral", "clean")
    }
    with ZipFile(s.file(run, run["stage"] + "/packets.zip")) as z:

        def read(h):
            data = z.read(h)
            assert c.digest(data) == h
            return data

        previous = None
        for r, d in zip(
            seal.rows(run, "clean"), seal.rows(run, "neutral"), strict=True
        ):
            a, t = r["index"], r["turn"]
            # The seal verifies intact-logit replay on every neutral answer.
            same = seal.POP + seal.LOCAL[:2]
            assert seal.match(r, same) == seal.match(d, same)
            if t == 0:
                previous = None
            if t:
                detail = None
                if not r["failure"] and previous is not None:
                    detail = audit(previous, r, d, read)
                yield dict(
                    document=a,
                    turn=t,
                    domain=r["domain"],
                    detail=detail,
                    delta=address[a, t, "clean"] - address[a, t, "neutral"],
                )
            previous = (
                None
                if r["failure"]
                else np.frombuffer(read(r["trace"]), "<f8").reshape(2, r["n"])[0]
            )


def describe(rows):
    present = [r for r in rows if r["detail"]]
    if not present:
        return dict(turns=len(rows), checked=0)
    summaries = {}
    for k in ("log_gap", "min_log_gap", "variation"):
        x = np.array([r["detail"][k] for r in present])
        summaries[k] = dict(
            zip(
                ("min", "q25", "median", "q75", "max"),
                np.percentile(x, [0, 25, 50, 75, 100]).tolist(),
                strict=True,
            )
        )
    stat = np.array([r["delta"] for r in present])
    return dict(
        turns=len(rows),
        checked=len(present),
        missing=len(rows) - len(present),
        categories=Counter(r["detail"]["category"] for r in present),
        moved=sum(r["detail"]["moved"] for r in present),
        visible=sum(r["detail"]["visible"] for r in present),
        better=int((stat > 1e-12).sum()),
        worse=int((stat < -1e-12).sum()),
        error=max(r["detail"]["error"] for r in present),
        **summaries,
    )


def main(pin):
    t, b = s.begin(
        "sensitivity",
        c.check(s.A / "stability.md", PLAN),
        s.R / "stability.py",
        "research/formal/TurnAttention.lean",
        s.A / "kernel.json",
        "tests/test_turn_stability.py",
        s.path("check"),
        s.path("result"),
    )
    assert __debug__
    check = s.read("check", pin)
    assert check["verified"]
    score = s.read("result", check["result"])
    runs = grade.ready(score["seal"])
    rows = list(observations(runs["motion"], s.rows(score, grade.TABLE)))
    assert len(rows) == 7483 and len({(r["document"], r["turn"]) for r in rows}) == 7483
    v = describe(rows)
    compare = score["pairs"]["motion-motion_neutral"]["later"]
    assert (v["better"], v["worse"], v["visible"]) == (
        compare["f1"]["better"],
        compare["f1"]["worse"],
        compare["different"],
    )
    by = {d: describe([r for r in rows if r["domain"] == d]) for d in grade.GROUPS}
    files = {ROWS: c.rows(s.W / ROWS, rows)}
    s.finish("sensitivity", t, b, check=pin, summary=v, domains=by, files=files)


if __name__ == "__main__":
    main(*sys.argv[1:])
