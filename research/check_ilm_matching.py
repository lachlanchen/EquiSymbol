"""Do distinct source impressions help each other? One sample per face and size."""

from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from time import perf_counter
import gzip
import json
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from radial.ilm import matching as mt
from radial.ilm.ink import measure
from research import ilm_matching_fonts as plan
from research.fit_ilm_palette import authenticated, anchors, render, book, FIT, EXTRA
from research.ilm_matching_fonts import require as check

ROWS = plan.HOME / "faces.jsonl.gz"
RESULT = plan.HOME / "letters.json"
MODES = ("align", "nearest")


def matching2(X):
    # Independent float64 assignment on integers in the exact range.
    r, c = linear_sum_assignment(X, maximize=True)
    return int(X[r, c].sum())


def confirm(a, palette, mode, w):
    rows = np.asarray([i for i in range(len(w.samples)) if i not in w.fixed], int)
    c = np.asarray(w.free, int)
    quant = np.rint(mt.rewards(palette, a, mode) * mt.Q).astype("i8")
    t = quant[rows][:, c].copy()
    top = matching2(t)
    check(top == w.optimum.total, "objective mismatch")
    second = None
    for i, j in enumerate(w.optimum.choice):
        if len(c) == 1:
            break
        before = t[i, j]
        t[i, j] = -(1 << 50)
        other = matching2(t)
        t[i, j] = before
        second = max(other, second) if second is not None else other
    check((top - second if second is not None else None) == w.optimum.gap, "gap mismatch")


def assess(x, k, palette, mode):
    before = x.copy()
    start = perf_counter()
    independent = palette.indices(x, mode)
    middle = perf_counter()
    changed, w = mt.collection(palette, x, mode)
    end = perf_counter()
    check(
        np.array_equal(before, x) and np.array_equal(x[:, -2:], changed[:, -2:]),
        "glyph or location overwritten",
    )
    keys = [bytes(row[: mt.MEASURED]) for row in x]
    known = dict(zip(w.samples, w.columns, strict=True))
    new = [known.get(b, -1) for b in keys]
    absent = ~np.any(x[:, : mt.INK], axis=1)
    check(
        all(
            np.array_equal(
                changed[j, : mt.MEASURED], (x[j, : mt.MEASURED] if col == -1 else palette.centers[col])
            )
            for j, col in enumerate(new)
        ),
        "coded output",
    )
    check(np.array_equal(absent, np.array(new) == -1), "empty")
    distinct = np.unique(x[~absent, : mt.MEASURED], axis=0)
    check(tuple(map(bytes, distinct)) == w.samples, "order mismatch")
    confirm(distinct, palette, mode, w)
    old = independent == k
    hit = np.array(new) == k
    return dict(
        local=independent.tolist(),
        collective=new,
        marks=int(old.sum()),
        now=int(hit.sum()),
        all=int(old.all()),
        whole=int(hit.all()),
        gains=int((~old & hit).sum()),
        losses=int((old & ~hit).sum()),
        changed=int(sum(a != b for a, b in zip(independent, new, strict=True))),
        empty=int(absent.sum()),
        ambiguous=len(x) - int(absent.sum()) - len(known),
        tied=int(not w.unique),
        rounding=sum(u != v for u, v in zip(w.local, w.rounded, strict=True)),
        fixed=len(w.fixed),
        score=asdict(w.optimum),
        independent_seconds=middle - start,
        set_seconds=end - middle,
    )


def face(palette, f, size, ref, counts):
    relative = f["file"]
    source = plan.ROOT / relative
    rows = [measure(render(c, source, size)) for c, _ in ref]
    names = [ch for ch, g in ref]
    order = sorted(
        range(len(ref)),
        key=lambda i: sha256(f"ILM-set-1/{relative}/{size}/{names[i]}".encode()).digest(),
    )
    for count in counts:
        take = order[:count]
        x = np.stack([rows[i] for i in take])
        yield dict(
            file=relative,
            family=f["family"],
            size=size,
            n=count,
            ink=sha256(x.tobytes()).hexdigest(),
            columns=take,
            **{mode: assess(x, np.asarray(take), palette, mode) for mode in MODES},
        )


def interval(y, draws):
    values = y[draws].mean(axis=1)
    lo, hi = np.percentile(values, [2.5, 97.5])
    return dict(mean=y.mean(), lo=lo, hi=hi)


def compare(rows, families, draws, mode, n):
    items = defaultdict(list)
    subtotal = defaultdict(int)
    for r in rows:
        if r["n"] != n:
            continue
        t = r[mode]
        for key in (
            "marks",
            "now",
            "all",
            "whole",
            "losses",
            "gains",
            "changed",
            "empty",
            "ambiguous",
            "tied",
            "rounding",
            "fixed",
            "independent_seconds",
            "set_seconds",
        ):
            subtotal[key] += t[key]
        items[r["family"]].append([t["marks"] / n, t["now"] / n, t["all"], t["whole"]])
    means = np.array([np.mean(items[name], axis=0) for name in families])
    weight = {name: np.mean(t, axis=0).tolist() for name, t in items.items()}
    return dict(
        count=sum(map(len, items.values())),
        total=dict(subtotal),
        rates=means.mean(axis=0).tolist(),
        families=weight,
        mark=interval(means[:, 1] - means[:, 0], draws),
        set=interval(means[:, 3] - means[:, 2], draws),
    )


def main(pin):
    start = book.begin()
    check(not ROWS.exists() and not RESULT.exists(), "already run")
    enroll = plan.accepted(pin)
    palette, _ = authenticated(enroll["fit"])
    ref = anchors(book.read(FIT)["bindings"]["source"])
    check(
        len(ref) == 26
        and np.array_equal(np.stack([measure(g)[: mt.MEASURED] for _, g in ref]), palette.centers),
        "original training anchors",
    )
    rows = [
        r for f in enroll["faces"] for n in plan.SIZES for r in face(palette, f, n, ref, plan.COUNTS)
    ]
    counts = len(enroll["faces"]) * len(plan.SIZES) * len(plan.COUNTS)
    check(len(rows) == counts, "missing")
    families = sorted(enroll["families"])
    draws = np.random.Generator(np.random.PCG64(604247)).integers(
        0, len(families), size=(10000, len(families))
    )
    by_mode = {
        mode: {str(n): compare(rows, families, draws, mode, n) for n in plan.COUNTS} for mode in MODES
    }
    gate = all(by_mode["align"]["26"][outcome]["lo"] > 0 for outcome in ("mark", "set"))
    older = [
        next(face(palette, dict(file=str(path.relative_to(plan.ROOT)), family=kind), n, ref, [26]))
        for kind, (path, n) in EXTRA.items()
    ]
    raw = b"".join(
        (json.dumps(r, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
        for r in rows
    )
    with ROWS.open("xb") as f:
        f.write(gzip.compress(raw, mtime=0))
    record = dict(
        panel=pin,
        count=len(rows),
        modes=by_mode,
        passed=gate,
        earlier=older,
        bindings={
            str(p): plan.digest(p)
            for p in (
                "radial/ilm/matching.py",
                "research/check_ilm_matching.py",
                "radial/ilm/palette.py",
                "research/fit_ilm_palette.py",
                "radial/ilm/ink.py",
            )
        },
        rows=plan.digest(ROWS),
        cost=book.cost(start),
    )
    with RESULT.open("x") as f:
        json.dump(record, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(plan.digest(RESULT), record["cost"], gate)


if __name__ == "__main__":
    main(*sys.argv[1:])
