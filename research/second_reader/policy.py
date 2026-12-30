"""One native read, with a second reading only on a minority or tied action."""

from __future__ import annotations

import math
import numpy as np

VIEWS = ("page", "phone")
COLLECTIONS = ("wiki", "reddit")
ARMS = ("8b", "2b")
B = 10000
SEED = 30270125


def redirect(reply, trace):
    if reply["stop"] != "complete":
        if trace is not None or reply["text"] is not None:
            raise ValueError("Unexpected reading for an incomplete request")
        return True
    prob = trace["probability"]
    if not math.isfinite(prob) or not 0 <= prob <= 1:
        raise ValueError("Invalid native confidence")
    return not (reply["text"] and reply["text"].strip() and prob > 0.5)


def lottery(cost, mask, weights):
    """Probabilities for independent review with the same expected total cost."""
    return (weights @ (cost * mask)) / (weights @ cost)


def table(rows, arm):
    """Per-action values. Timing includes both calls on referrals."""

    def data(k):
        return np.array(
            [
                [r["arms"][k][name] for name in ("f1", "exact", "answered", "ns")]
                for r in rows
            ],
            dtype=np.float64,
        )

    small, large = data("lines"), data(arm)
    ask = np.array([r["review"] for r in rows], dtype=bool)
    reviewed = np.where(ask[:, None], large, small)
    reviewed[:, 3] += ask * small[:, 3]
    if np.any(small[:, 3] <= 0) or np.any(large[:, 3] <= 0):
        raise ValueError("Empty timing")
    return small, large, reviewed, ask


def point(rows, arm):
    a, b, c, m = table(rows, arm)

    def collect(x):
        return dict(
            n=len(x),
            f1=float(x[:, 0].mean()) if len(x) else None,
            exact=int(x[:, 1].sum()),
            answered=int(x[:, 2].sum()),
            ns=int(x[:, 3].sum()),
        )

    durations = b[:, 3]
    k = int(m.sum())
    delta = b[:, 0] - a[:, 0]
    low, high = np.sort(delta), np.sort(delta)[::-1]

    def bound(x):
        return float((a[:, 0].sum() + x[:k].sum()) / len(x))

    floor, ceil = bound(low), bound(high)
    assert floor - 1e-12 <= c[:, 0].mean() <= ceil + 1e-12
    changes = c[:, 1] - a[:, 1]

    def agreement(name):
        return sum(
            int(
                (not r["review"] and name == "lines")
                or (r["review"] and name == arm)
                or r["same"][arm]
            )
            * int(r["arms"][name]["answered"])
            for r in rows
        )

    expected = {}
    for name, q in (
        ("count", k / len(a)),
        ("time", durations[m].sum() / durations.sum()),
    ):
        out = a.copy()
        out[:, :3] += q * (b[:, :3] - a[:, :3])
        out[:, 3] += q * b[:, 3]
        expected[name] = dict(
            f1=float(out[:, 0].mean()),
            exact=float(out[:, 1].sum()),
            answered=float(out[:, 2].sum()),
            ns=float(out[:, 3].sum()),
            rate=float(q),
        )
    assert math.isclose(expected["time"]["ns"], float(c[:, 3].sum()), abs_tol=1e-4)
    assert int(c[:, 3].sum()) == sum(
        r["arms"]["lines"]["ns"] + int(r["review"]) * r["arms"][arm]["ns"] for r in rows
    )
    return dict(
        n=len(a),
        assigned=k,
        fraction=k / len(a),
        lines=collect(a),
        companion=collect(b),
        rule=collect(c),
        kept=collect(a[~m]),
        referred=collect(a[m]),
        second=collect(b[m]),
        gain=int((changes > 0).sum()),
        loss=int((changes < 0).sum()),
        agreement_lines=agreement("lines"),
        agreement_companion=agreement(arm),
        lower=floor,
        upper=ceil,
        lottery=expected,
    )


def strata(rows, arm):
    """One table per combination. Only within-table lotteries and bounds apply."""
    out = {}
    for name in (*COLLECTIONS, "all"):
        part = [r for r in rows if name == "all" or r["corpus"] == name]
        intact = [r for r in part if r["part"] == "intact"]
        control = [r for r in part if r["part"] == "other"]
        out[name] = {}
        for key, selected in [
            ("intact", intact),
            ("page", [r for r in intact if r["view"] == "page"]),
            ("phone", [r for r in intact if r["view"] == "phone"]),
            (
                "original",
                [r for r in intact if r["view"] == "phone" and r["slot"] == 0],
            ),
            ("other", control),
        ]:
            data = point(selected, arm)
            if name == "all" or key == "intact":
                for k in ("lottery", "upper", "lower"):
                    del data[k]
            out[name][key] = data
    return out


def replicas(rows, seed=SEED, n=B):
    """Keep both questions and both images of the article together."""
    out = {}
    rng = np.random.Generator(np.random.PCG64(seed))
    for g in COLLECTIONS:
        group = {r["cluster"] for r in rows if r["corpus"] == g}
        if len(group) < 2:
            raise ValueError("Too few article families")
        ind = {key: i for i, key in enumerate(sorted(group))}
        k = len(group)
        draws = rng.integers(k, size=(n, k))
        w = np.zeros((n + 1, k), dtype=np.float64)
        w[0] = 1
        np.add.at(w[1:], (np.arange(n)[:, None], draws), 1)
        out[g] = (ind, w)
    return out


def samples(rows, arm, index):
    labels = ("lines", "companion", "rule", "count", "time")
    metrics = []
    for g in COLLECTIONS:
        col = []
        ind, w = index[g]
        for view in VIEWS:
            field = [
                r
                for r in rows
                if r["corpus"] == g and r["view"] == view and r["part"] == "intact"
            ]
            a, b, p, m = table(field, arm)
            weights = w[:, [ind[r["cluster"]] for r in field]]
            weights /= weights.sum(axis=1, keepdims=True)
            cost = b[:, 3]
            cq = weights @ m.astype(float)
            tq = lottery(cost, m, weights)
            # A second call adds to time, whereas its answer replaces the first.
            all_arms = np.stack([weights @ a, weights @ b, weights @ p], axis=1)
            first, second = all_arms[:, 0, :], all_arms[:, 1, :]
            change = second - first
            change[:, 3] = second[:, 3]
            uniform = np.stack([first + q[:, None] * change for q in (cq, tq)], axis=1)
            assert np.allclose(uniform[:, 1, 3], all_arms[:, 2, 3], rtol=1e-12)
            out = np.concatenate([all_arms, uniform], axis=1)
            control = [
                r
                for r in rows
                if r["corpus"] == g and r["view"] == "phone" and r["slot"] == 0
            ]
            obs = []
            for part in ("intact", "other"):
                subset = [r for r in control if r["part"] == part]
                wp = w[:, [ind[r["cluster"]] for r in subset]]
                wp /= wp.sum(axis=1, keepdims=True)
                obs.append(wp @ table(subset, arm)[2][:, :2])
            col.append((out, cq, tq, obs[0] - obs[1]))
        metrics.append(tuple((x + y) * 0.5 for x, y in zip(*col, strict=True)))
    f, review, time, displace = tuple(
        (x + y) * 0.5 for x, y in zip(*metrics, strict=True)
    )
    assert np.isfinite(f).all()

    def band(v):
        lo, hi = np.quantile(v[1:], [0.025, 0.975], method="linear")
        return dict(value=float(v[0]), lo=float(lo), hi=float(hi))

    values = {
        k: {
            key: band(f[:, j, x])
            for x, key in enumerate(("f1", "exact", "answered", "nanoseconds"))
        }
        for j, k in enumerate(labels)
    }
    change = {
        k: band(f[:, 2, 0] - f[:, j, 0]) for j, k in enumerate(labels) if k != "rule"
    }
    return dict(
        metrics=values,
        f1_difference=change,
        ratio=band(f[:, 1, 3] / f[:, 2, 3]),
        sent=band(review),
        time_fraction=band(time),
        displacement=band(displace[:, 0]),
        displacement_exact=band(displace[:, 1]),
    )


def summarize(rows, arm, index):
    by = strata(rows, arm)
    ci = samples(rows, arm, index)
    cells = [by[g][v] for g in COLLECTIONS for v in VIEWS]
    # Independent means from the four raw tables.
    oracle = {
        name: float(np.mean([p[name] for p in cells])) for name in ("upper", "lower")
    }
    for k, m in ci["metrics"].items():
        seq = [p["lottery"][k] if k in ("count", "time") else p[k] for p in cells]
        for key in ("exact", "answered", "ns", "f1"):
            mean = sum(
                p[key] / (c["n"] if key != "f1" else 1)
                for p, c in zip(seq, cells, strict=True)
            ) / len(seq)
            assert math.isclose(
                mean,
                m[("nanoseconds" if key == "ns" else key)]["value"],
                abs_tol=1e-10,
                rel_tol=1e-12,
            )
    checks = {
        k: v["lo"] > 0 for k, v in ci["f1_difference"].items() if k != "companion"
    }
    checks.update(
        quality=ci["f1_difference"]["companion"]["lo"] > -0.03,
        covered=ci["metrics"]["rule"]["answered"]["value"] >= 0.95
        and by["all"]["intact"]["rule"]["answered"] >= 0.95 * by["all"]["intact"]["n"],
        size=all(by[g]["intact"]["n"] >= 4 * 64 for g in COLLECTIONS),
        faster=ci["ratio"]["lo"] > 1,
    )
    return dict(
        totals=by,
        estimates=ci,
        limits=oracle,
        checks=checks,
        eligible=all(checks.values()),
    )
