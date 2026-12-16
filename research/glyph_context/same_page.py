"""Matched question effects on the same passage, using frozen teacher targets."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import math
import sys
from time import perf_counter

import numpy as np

from research.stream_legend import read, sha, write
from research.glyph_law.inputs import bounds
from . import addresses as ad, tower as vis, correlation as cc
from research.pooled_reader import teacher as lang

PLAN = ad.PUBLIC / "same-page.md"
REPORT = ad.PUBLIC / "same-page.json"
SEED = 602907
DRAWS = 10000


def windows(row):
    a = int(row["first"])
    b = a + int(row["question"])
    return slice(a, b), slice(b, a + int(row["total"]))


def select(rows, keys, ordinals, held):
    """Every choice is made from the roster and geometry before reading activations."""
    pages = defaultdict(list)
    for i in np.flatnonzero(held):
        query, section = windows(rows[i])
        pages[(int(rows[i]["group"]), keys[section].tobytes())].append(int(i))
    counts = Counter(requests=int(np.count_nonzero(held)), pages=len(pages))
    pairs = []
    for (group, body), indices in pages.items():
        options = []
        if len(indices) < 2:
            counts["unique"] += 1
            continue
        for i, j in combinations(indices, 2):
            a, x = windows(rows[i])
            b, y = windows(rows[j])
            if a.stop - a.start != b.stop - b.start or np.array_equal(keys[a], keys[b]):
                continue
            assert keys[x].tobytes() == body == keys[y].tobytes()
            same = np.array_equal(ordinals[x] - int(rows[i]["base"]), ordinals[y] - int(rows[j]["base"]))
            options.append((not same, i, j))
        if not options:
            counts["no_distinct_fixed_width"] += 1
            continue
        shift, i, j = min(options)
        r = np.frombuffer(body, dtype="<u2")
        if len(np.unique(r)) == len(r):
            counts["no_repeats"] += 1
            continue
        counts["shifted" if shift else "fixed"] += 1
        pairs.append((i, j, group, not shift))
    assert (
        counts["pages"]
        == len(pairs) + counts["no_repeats"] + counts["no_distinct_fixed_width"] + counts["unique"]
    )
    return pairs, dict(counts)


def contrast(x, y, included, counts):
    """Demean after projection. The operation commutes with a linear readout."""
    table = np.zeros((len(counts), x.shape[1]), np.float64)
    np.add.at(table, y, x)
    return (x - table[y] / counts[y, None])[included]


def score(x1, x2, y1, y2):
    a = x1 - x2
    b = y1 - y2
    v = float(np.vdot(a, b))
    w = float(np.vdot(x1, y1) + np.vdot(x2, y2) - np.vdot(x1, y2) - np.vdot(x2, y1))
    u, t = float(np.vdot(a, a)), float(np.vdot(b, b))
    norm = math.sqrt(u * t)
    assert np.isclose(w, v, rtol=1e-11, atol=1e-9) and abs(v) <= norm + 1e-9
    return dict(
        cosine=v / norm if norm else 0.0,
        sign=int(v > 0) - int(v < 0),
        drift=abs(v - w),
        changed_visual=u,
        changed_language=t,
        total_visual=float(np.vdot(x1, x1) + np.vdot(x2, x2)),
        total_language=float(np.vdot(y1, y1) + np.vdot(y2, y2)),
        inactive=int(not norm),
    )


def summary(items, draws=DRAWS):
    if not items:
        return dict(n=0)
    n = len(items)
    cols = np.array([[v["cosine"], v["sign"]] for v in items], dtype=np.float64)
    means = cols.mean(0)
    rng = np.random.Generator(np.random.PCG64(SEED))
    a = rng.integers(n, size=(draws, n))
    limits = np.percentile(cols[a].mean(1), [2.5, 97.5], axis=0)

    def total(k):
        return math.fsum(v[k] for v in items)

    ref = {}
    for key in ("visual", "language"):
        # Half the squared change relative to single-question energy, i.e.
        # total difference energy divided by the sum for the two views.
        den = total("total_" + key)
        ref[key] = total("changed_" + key) / den if den else None
    return dict(
        n=n,
        cosine=float(means[0]),
        balance=float(means[1]),
        cosine_ci=limits[:, 0].tolist(),
        balance_ci=limits[:, 1].tolist(),
        positive=int((cols[:, 1] > 0).sum()),
        negative=int((cols[:, 1] < 0).sum()),
        zero=int((cols[:, 1] == 0).sum()),
        inactive=int(total("inactive")),
        changed=ref,
        marks=int(total("positions")),
        maximum_drift=max(v["drift"] for v in items),
    )


def analyze(rows, keys, slots, pairs, pictures, words, basis):
    x, y = basis["visual"], basis["language"]
    for i, j, g, fixed in pairs:
        _, a = windows(rows[i])
        _, b = windows(rows[j])
        assert (
            np.array_equal(keys[a], keys[b]) and a.start - rows[i]["first"] == b.start - rows[j]["first"]
        )
        _, ids, sizes = np.unique(keys[a], return_inverse=True, return_counts=True)
        included = sizes[ids] > 1

        def features(column, view):
            return contrast(column.astype(np.float64) @ view, ids, included, sizes)

        z = score(
            features(pictures[a], x),
            features(pictures[b], x),
            features(words[slots[a]], y),
            features(words[slots[b]], y),
        )
        yield dict(group=g, fixed=fixed, positions=int(included.sum()), **z)


def main(pin, plan):
    start = perf_counter()
    root = bounds(3, False)
    if REPORT.exists() or not plan or sha(PLAN) != plan:
        raise ValueError("Keep the registered design and first results")
    digest = sha(__file__)
    report = cc.authenticated(pin)
    b = report["bindings"]
    record = ad.certified(vis.FIRST)
    _, rows = ad.index.certify(ad.INDEX)
    _, keys, _, _, hold = ad.inputs(record)
    slots = np.memmap(ad.index.DIRECTORY / "endings", "<u4", "r")
    pairs, counts = select(rows, keys, slots, hold)
    assert counts["requests"] == record["reserved"]
    order = hashlib.sha256(np.asarray(pairs, dtype="<u4").tobytes()).hexdigest()
    assert sha(vis.CACHE) == read(vis.REPORT)["sha256"] and sha(lang.FILE) == read(lang.REPORT)["sha256"]
    assert b["visual"] == sha(vis.REPORT) and b["text"] == sha(lang.REPORT)
    n = record["positions"]
    pictures = np.memmap(vis.CACHE, "i1", "r", shape=(n, vis.DIM))
    words = np.memmap(lang.FILE, "i1", "r", shape=(read(lang.REPORT)["tokens"], lang.DIM))
    with np.load(cc.BASIS, allow_pickle=False) as archive:
        records = list(analyze(rows, keys, slots, pairs, pictures, words, dict(archive)))
    fixed = summary([v for v in records if v["fixed"]])
    shifted = summary([v for v in records if not v["fixed"]])
    assert counts.get("fixed", 0) == fixed["n"] and counts.get("shifted", 0) == shifted["n"]
    count_pass = fixed["n"] >= 32
    positive = count_pass and all(fixed[k][0] > 0 for k in ("balance_ci", "cosine_ci"))
    strata = {}
    for i, k in enumerate(ad.COLLECTIONS):
        sub = [v for v in records if v["group"] == i]
        strata[k] = dict(all=summary(sub), fixed=summary([v for v in sub if v["fixed"]]))
    joined = summary(records)
    cost = ad.receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] <= 600 and sha(__file__) == digest
    write(
        REPORT,
        dict(
            projection=pin,
            protocol=plan,
            code=digest,
            selected=order,
            counts=counts,
            fixed=fixed,
            changed_positions=shifted,
            pooled=joined,
            groups=strata,
            status=dict(admitted=count_pass, positive=positive),
            draws=DRAWS,
            seed=SEED,
            cost=cost,
        ),
    )
    print("terminal", sha(REPORT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
