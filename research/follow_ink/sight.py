"""Inspect whether the first visual distribution follows a change in question."""

from collections import Counter
import math
import sys
import unicodedata

import numpy as np
from . import grade, closure, generate as g
from .study import E, R, W, ARMS, FITS, LANGS, SEED, c, receipt, start, publish


def normalize(row):
    x = np.asarray(row, dtype=np.float64)
    if x.ndim != 1 or not (np.isfinite(x) & (x > 0)).all():
        raise ValueError("All unpadded softmax cells must be positive")
    return x / math.fsum(x)


def positive(w):
    z = math.fsum(v for i, v in w)
    if z <= 0 or any(v <= 0 for i, v in w) or len(set(i for i, _ in w)) != len(w):
        raise ValueError("Need a genuine distribution over a region")
    return {i: v / z for i, v in w}


def direction(m, n):
    return int(m > n) - int(m < n)


def law(dist, a, b):
    j = int(np.argmax(dist))
    own = math.fsum(dist[i] for i in a)
    other = math.fsum(dist[i] for i in b)
    kl = math.fsum(v * math.log(v / dist[i]) for i, v in a.items())
    k = len(a)
    low = math.log1p(1 / k)
    if kl + 1e-10 < -math.log(own) or (j not in a and kl + 1e-10 < low):
        raise ArithmeticError("Spatial certificate contradicted")
    return dict(
        peak=j,
        hit=j in a,
        own=own,
        other=other,
        kl=kl,
        threshold=low,
        certified=kl < low - 1e-10,
        preference=direction(own, other),
    )


def attention(x, y, u, v):
    p, q = map(normalize, (x, y))
    if len(p) != len(q):
        raise ValueError("These questions do not have a common grid")
    s, t = map(positive, (u, v))
    a = law(p, s, t)
    b = law(q, t, s)
    separate = s.keys().isdisjoint(t)
    mean = (a["kl"] + b["kl"]) * 0.5
    gap = min(a["own"] - b["other"], b["own"] - a["other"])
    lower = 2 * math.exp(-mean) - 1
    if separate and gap < lower - 1e-10:
        raise ArithmeticError("A first region did not move by its lower bound")
    sign = direction(a["own"] * b["own"], a["other"] * b["other"])
    return dict(
        disjoint=separate,
        left=a,
        right=b,
        kl=mean,
        implied=lower,
        movement=gap,
        different=a["peak"] != b["peak"],
        both=a["hit"] and b["hit"],
        blind_excluded=separate and mean < math.log(2) - 1e-10,
        both_prefer=min(a["preference"], b["preference"]) > 0,
        both_reversed=max(a["preference"], b["preference"]) < 0,
        ties=a["preference"] == 0 or b["preference"] == 0,
        assignment=sign,
    )


def paths(bank, meta, grades, targets):
    points = {}
    for arm in ARMS:
        info = meta[arm]
        folder = W / "replies" / arm
        step = {}
        for x in c.consume(folder / g.FILES[0], info["files"][g.FILES[0]]):
            j = x["row"]
            v = x["view"]
            issued = x["record"]
            item = grades[j]
            cell = item["arms"][arm][v]
            if (
                x["id"] != item["id"]
                or x["key"] != item["key"]
                or x["lang"] != item["lang"]
                or j != item["row"]
                or issued["visible"] != cell["visible"]
                or (j, v) in step
            ):
                raise ValueError("Incorrect emitted answer")
            answer = targets[j][0]
            correct = (
                issued["stop"] != "cap"
                and issued["text"] is not None
                and (
                    unicodedata.normalize("NFKC", issued["text"]).strip()
                    == unicodedata.normalize("NFKC", answer).strip()
                )
            )
            if (
                correct != cell["exact"]
                or issued["stop"] != cell["stop"]
                or len(issued["feedback"]) != cell["decisions"]
            ):
                raise ArithmeticError("Raw reply does not support reported grade")
            step[j, v] = x["trace"]
        if len(step) != len(bank.rows) * len(g.views(arm)):
            raise ValueError("Incomplete results")
        if arm not in FITS:
            continue
        with (folder / g.FILES[3]).open("rb") as f:
            for i in range(0, len(grades), 2):
                for view in ("photo", "typed"):
                    reads = [closure.attention(f, step[j, view])[0] for j in (i, i + 1)]
                    cells = [entry["arms"][arm][view] for entry in grades[i : i + 2]]
                    spans = [targets[j][2][0] for j in (i, i + 1)]
                    rec = attention(*reads, *spans)
                    for cell, piece in zip(
                        cells, [rec["left"], rec["right"]], strict=True
                    ):
                        if (
                            cell["first"]["top"] != piece["peak"]
                            or cell["first"]["hit"] != piece["hit"]
                        ):
                            raise ArithmeticError("First cell does not match")
                    rec["correct"] = sum(c["exact"] for c in cells)
                    points.setdefault((i, view), {})[arm] = rec
    return [
        dict(row=i, lang=grades[i]["lang"], key=grades[i]["key"], view=v, arms=value)
        for (i, v), value in points.items()
    ]


def report(rows):
    n = len(rows)
    if not n:
        return dict(n=0)
    return dict(
        n=n,
        mean_kl=sum(d["kl"] for d in rows) / n,
        guaranteed=sum(r[s]["certified"] for r in rows for s in ("left", "right")),
        hits=sum(r[s]["hit"] for r in rows for s in ("left", "right")),
        assignment=dict(Counter(str(r["assignment"]) for r in rows)),
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "both",
                "both_prefer",
                "different",
                "blind_excluded",
                "both_reversed",
                "ties",
            )
        },
    )


def summary(pairs):
    out = {}
    rng = np.random.Generator(np.random.PCG64(SEED))
    for lang in LANGS:
        if not any(r["lang"] == lang for r in pairs):
            continue
        d = out[lang] = {}
        by_lang = [r for r in pairs if r["lang"] == lang]
        n = len(by_lang) // 2
        draw = rng.integers(n, size=(10000, n))
        for view in ("photo", "typed"):
            candidates = [r["arms"] for r in by_lang if r["view"] == view]
            if any(
                r["write"]["disjoint"] != r["follow"]["disjoint"] for r in candidates
            ):
                raise ArithmeticError("Different reference supports")
            sub = d[view] = {}
            for split in (True, False):
                keep = np.array([r["write"]["disjoint"] == split for r in candidates])
                data = sub["disjoint" if split else "overlap"] = {}
                for a in FITS:
                    values = [r[a] for r, b in zip(candidates, keep, strict=True) if b]
                    data[a] = dict(
                        total=report(values),
                        neither_right=report([z for z in values if z["correct"] == 0]),
                    )
                if split and keep.any():
                    # Apply the same article draws before selecting the disjoint subset.
                    sizes = keep[draw].sum(1)
                    for key in ("both", "both_prefer"):
                        delta = np.array(
                            [
                                int(r["follow"][key]) - int(r["write"][key])
                                for r in candidates
                            ]
                        )
                        total = (delta * keep)[draw].sum(1)
                        sample = total[sizes > 0] / sizes[sizes > 0]
                        data[key] = dict(
                            estimate=float(delta[keep].mean()),
                            ci=np.quantile(sample, [0.025, 0.975]).tolist(),
                            draws=len(sample),
                        )
    return out


def recount(rows, primary):
    rng = np.random.Generator(np.random.PCG64(SEED))
    tally = {}
    for k, lang in enumerate(LANGS):
        items = [r["arms"] for r in rows if r["lang"] == lang]
        if not items:
            continue
        if len(items) % 2:
            raise ValueError("Unpaired question")
        n = len(items) // 2
        idx = rng.integers(n, size=(10000, n))
        responses = {}
        for a in ARMS:
            responses[a] = {}
            for v in g.views(a):
                x = np.array([z[a][v]["exact"] for z in items], int).reshape(n, 2)
                pair = x.prod(1)
                samp = primary["languages"][lang][a][v]
                if (int(x.sum()), int(pair.sum())) != (samp["exact"], samp["both"]):
                    raise ArithmeticError("Incorrect complete counts")
                responses[a][v] = pair
                if v == "exchanged":
                    responses[a]["primary"] = responses[a]["photo"] * (x.sum(1) == 0)

        def recheck(target, k, v, draws):
            lo, hi = sorted(draws)[249:251], sorted(draws)[9749:9751]
            if not np.allclose(
                [v, 0.025 * lo[0] + 0.975 * lo[1], 0.975 * hi[0] + 0.025 * hi[1]],
                [target[k]["delta"], *target[k]["ci"]],
                rtol=0,
                atol=1e-12,
            ):
                raise ArithmeticError("Invalid paired interval " + k)

        for name, (a, v), (b, u) in grade.contrasts():
            left = responses[a][v]
            right = responses[b][u]
            actual = (left.sum() - right.sum()) / n
            marginal = (left[idx].sum(1) - right[idx].sum(1)) / n
            recheck(primary["contrasts"][lang], name, actual, marginal)
            if k < 2:
                x, y = tally.get(name, (0, 0))
                tally[name] = (x + actual / 2, y + marginal / 2)
    for name, (x, y) in tally.items():
        recheck(primary["contrasts"]["mean"], name, x, y)


def run(seal, pin, spec):
    tick = start("sight")
    primary = receipt("result", pin)
    c.check(E / "sight.md", spec)
    if primary["freeze"] != seal:
        raise ValueError("Wrong freeze")
    bank, data = closure.authenticated(seal)
    grades = list(c.consume(E / "grades.jsonl.gz", primary["rows"]))
    points = paths(bank, data, grades, grade.annotated(bank))
    recount(grades, primary)
    if len(points) != len(grades):
        raise ValueError("Need both formats")
    publish(
        "sight",
        dict(
            bindings=c.pins(
                (
                    E / "sight.md",
                    E / "proof.json",
                    "research/formal/FollowInk.lean",
                    R / "sight.py",
                    R / "grade.py",
                )
            ),
            result=pin,
            freeze=seal,
            recounted=sum(s["totals"]["count"] for s in data.values()),
            pairs=c.rows(E / "paths.jsonl.gz", points),
            by_language=summary(points),
        ),
        tick,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
