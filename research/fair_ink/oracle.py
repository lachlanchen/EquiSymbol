"""Population optima at shared answer histories, restricted to observed successors.

Ten annotators define an empirical distribution. No fitted reader is queried.
A second calculation explicitly varies the lucky annotator and recomputes each
gradient contribution, without using the square-root expectation formula.
"""

from collections import Counter, defaultdict
from functools import lru_cache
from math import fsum
import numpy as np

FORMS = ("physical", "shuffle", "flat")
TOL = 1e-8


def modes(q):
    return set(np.flatnonzero(q.max() - q <= TOL))


def stationarity(p, groups):
    """Return expected loss and negative gradient, then optimize by reweighting."""
    if len(groups) != 4 or not (
        p.ndim == 1 and (p > 0).all() and abs(p.sum() - 1) < 1e-12
    ):
        raise ValueError("Expected four partitions of a positive law")
    blocks = []
    for group in groups:
        keys = np.asarray(group)
        _, inverse = np.unique(keys, return_inverse=True)
        mat = np.eye(inverse.max() + 1)[inverse.reshape(-1)].T
        if mat.shape[1] != len(p):
            raise ValueError("One prefix key per action")
        t = mat @ p
        c = t * np.sqrt(0.6 + 0.4 * t) + (1 - t) * np.sqrt(0.4 * t)
        blocks.append((mat, c))

    def value(q):
        loss = 1 - p @ np.log(q)
        gain = p / q
        for mat, c in blocks:
            root = np.sqrt(mat @ q)
            gain += mat.T @ (c / root) * 0.125
            loss -= 0.25 * c @ root
        return loss, gain

    q = p.copy()
    for step in range(1, 257):
        final, g = value(q)
        if np.ptp(g) < 1e-12:
            break
        q = q * g
        q /= q.sum()
    else:
        raise ArithmeticError("Stationarity not reached")
    return q, final, g, step


def direct(p, q, groups):
    affinity = 0.0
    grad = np.zeros_like(q)
    proper = np.zeros_like(q)
    for y, prob in enumerate(p):
        r = p * 0.4
        r[y] += 0.6
        affinity -= prob * np.log(q[y])
        grad[y] -= prob / q[y]
        proper[y] -= prob / p[y]
        for keys in groups:
            affinity += prob / 4
            for k in sorted(set(keys)):
                selected = [j for j, g in enumerate(keys) if g == k]
                a = fsum(p[j] for j in selected)
                b = fsum(q[j] for j in selected)
                c = fsum(r[j] for j in selected)
                affinity -= prob * (b * c) ** 0.5 / 4
                grad[selected] -= prob * (c / b) ** 0.5 / 8
                proper[selected] += prob * (a - c) / (8 * a**0.5)
    return affinity, grad, proper


@lru_cache(maxsize=16384)
def optimum(counts, groups):
    p = np.array(counts, dtype=float) / sum(counts)
    q, f, g, n = stationarity(p, groups)
    loss, grad, proper = direct(p, q, groups)
    gap = max(np.ptp(g), np.ptp(grad))
    error = max(abs(f - loss), np.abs(g + grad).max())
    unbiased = np.abs(proper + 1).max()
    if not (
        gap < 1e-10 and error < 1e-12 and unbiased < 1e-12 and abs(q.sum() - 1) < 1e-14
    ):
        raise ArithmeticError("Independent gradient or probability check failed")
    kl = p @ np.log2(p / q)
    base, fit = modes(p), modes(q)
    if kl < -1e-14:
        raise ArithmeticError("Negative divergence")
    return dict(
        q=tuple(q.tolist()),
        tv=float(abs(p - q).sum() / 2),
        bits=float(max(0, kl)),
        shift=not bool(base & fit),
        split=bool(base & fit) and not base.issubset(fit),
        merged=bool(fit - base) and bool(fit & base),
        tie=len(base) > 1,
        iterations=n,
        gap=float(gap),
        discrepancy=float(error),
        power_gap=float(unbiased),
    )


def local_labels(group, actions):
    ids = {}
    return tuple(ids.setdefault(int(group[j]), len(ids)) for j in actions)


def histories(paths, stop):
    nodes = defaultdict(Counter)
    for path in paths:
        if not path or path[-1] != stop or stop in path[:-1]:
            raise ValueError("Each spelling must end with exactly one close")
        for i, j in enumerate(path):
            nodes[path[:i]][j] += 1
    return nodes


def measure(paths, tables, stop):
    nodes = histories(paths, stop)
    branches = [k for k, v in nodes.items() if len(v) > 1]
    fixed = len(nodes) - len(branches)
    steps = sum(map(len, paths))
    part = sum(nodes[k].total() for k in branches)
    out = dict(
        branching=len(branches),
        fixed=fixed,
        steps=steps,
        branch_visits=part,
        first_branch=bool(() in branches),
        methods={},
    )
    for name in FORMS:
        records = []
        for history in branches:
            successor = nodes[history]
            actions = sorted(successor, key=lambda j: (-successor[j], j))
            counts = tuple(successor[j] for j in actions)
            full = tuple(range(len(actions)))
            if name == "flat":
                groups = (full,) * 4
            else:
                groups = tuple(
                    local_labels(group, actions) for group in tables[name]
                ) + (full,)
            entry = optimum(counts, groups)
            records.append((sum(counts), history, entry))

        def largest(k):
            return max((e[k] for _, _, e in records), default=0)

        methods = dict(
            excess=fsum(n * e["bits"] for n, _, e in records) / len(paths),
            tv_sum=fsum(n * e["tv"] for n, _, e in records),
            max_tv=largest("tv"),
            max_kl=largest("bits"),
            gap=largest("gap"),
            discrepancy=largest("discrepancy"),
            power_gap=largest("power_gap"),
            iterations=largest("iterations"),
            changed=sum(e["tv"] > TOL for _, _, e in records),
            first_tv=next((e["tv"] for _, h, e in records if not h), 0.0),
            first_kl=next((e["bits"] for _, h, e in records if not h), 0.0),
        )
        for feature in ("shift", "split", "merged", "tie"):
            methods[feature] = sum(e[feature] for _, _, e in records)
            methods["first_" + feature] = sum(
                e[feature] for _, h, e in records if not h
            )
        out["methods"][name] = methods
    return out


def summarize(rows, draws=10000):
    if not rows:
        raise ValueError("No representable questions")
    total = {
        k: sum(r[k] for r in rows)
        for k in ("steps", "branching", "fixed", "branch_visits", "first_branch")
    }
    n = len(rows)
    methods = {}
    for name in FORMS:
        items = [r["methods"][name] for r in rows]

        def add(k):
            return fsum(x[k] for x in items)

        values = {
            k: sum(x[k] for x in items)
            for k in (
                "changed",
                "tie",
                "shift",
                "split",
                "merged",
                "first_tie",
                "first_shift",
                "first_split",
                "first_merged",
            )
        }
        values.update(
            {
                k: max(x[k] for x in items)
                for k in (
                    "max_tv",
                    "max_kl",
                    "gap",
                    "discrepancy",
                    "power_gap",
                    "iterations",
                )
            }
        )
        values.update(
            mean_excess=add("excess") / n,
            mean_first_tv=add("first_tv") / n,
            mean_first_bits=add("first_kl") / n,
            weighted_tv=add("tv_sum") / total["steps"],
            weighted_branch_tv=add("tv_sum") / max(1, total["branch_visits"]),
            first_changed=sum(x["first_tv"] > TOL for x in items),
        )
        methods[name] = values
    sums = defaultdict(lambda: np.zeros(4))
    for r in rows:
        sums[r["photo"]] += np.asarray([1] + [r["methods"][k]["excess"] for k in FORMS])
    groups = np.stack([sums[k] for k in sorted(sums)])
    rng = np.random.Generator(np.random.PCG64(1200419))

    def delta(z):
        return (z[..., 1:2] - z[..., 2:]) / z[..., :1]

    results = []
    for i in range(0, draws, 64):
        idx = rng.integers(len(groups), size=(min(64, draws - i), len(groups)))
        results.append(delta(groups[idx].sum(axis=1)))
    samples = np.concatenate(results, axis=0)
    point = delta(groups.sum(axis=0))
    intervals = np.quantile(samples, [0.025, 0.975], axis=0)
    paired = {}
    for j, other in enumerate(FORMS[1:]):
        lo, hi = intervals[:, j]
        paired["physical-" + other] = dict(
            mean=float(point[j]),
            lower=float(lo),
            upper=float(hi),
            positive=sum(
                r["methods"]["physical"]["excess"]
                > r["methods"][other]["excess"] + 1e-14
                for r in rows
            ),
            negative=sum(
                r["methods"]["physical"]["excess"] + 1e-14
                < r["methods"][other]["excess"]
                for r in rows
            ),
        )
    return dict(
        n=n,
        photographs=len(groups),
        draws=draws,
        seed=1200419,
        tolerance=TOL,
        **total,
        methods=methods,
        paired=paired,
    )
