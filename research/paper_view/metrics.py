"""Paired counts, scan geometry and time. No test access in these reducers."""

from math import isfinite
import numpy as np
from .study import ARMS, QUESTIONS, SEED, pair, PAGES


def metrics(call, labels):
    status = {}
    for q in QUESTIONS:
        data = call["answers"][q]["record"]
        text = pair.clean(data["text"])
        ref = pair.clean(labels[q])
        ended = data["stop"] != "cap"
        status[q] = dict(
            hit=bool(ref and ended and ref == text),
            steps=len(data["feedback"]),
            stopped=ended,
        )
    return dict(
        **{k: v["hit"] for k, v in status.items()},
        both=all(v["hit"] for v in status.values()),
        caps=sum(not v["stopped"] for v in status.values()),
        decisions=sum(v["steps"] for v in status.values()),
        positions=call["positions"],
        seconds=call["total"],
        prepare=call["prepared"],
        write=call["write_s"],
        joules=call["joules"],
        same=pair.clean(call["answers"]["date"]["record"]["text"])
        == pair.clean(call["answers"]["total"]["record"]["text"]),
    )


def geometry(wh, region, labels, cuts):
    """Clip references to the visible photo. Treat all region edges as half-open."""
    w, h = wh
    x, y, r, b = region
    a = np.asarray(labels, dtype=int).reshape(-1, 4)
    u, v, e, f = np.clip(a, 0, [w, h, w, h]).T
    valid = (e > u) & (f > v)
    full = np.where(valid, (f - v) * (e - u), 0)
    kept = np.maximum(0, np.minimum(e, r) - np.maximum(u, x)) * np.maximum(
        0, np.minimum(f, b) - np.maximum(v, y)
    )
    inside = (
        valid & (u + e >= x * 2) & (u + e < r * 2) & (v + f >= y * 2) & (v + f < b * 2)
    )
    p, q, k, m = np.asarray(cuts, dtype=int).reshape(-1, 4).T
    hit = 0
    for j in range(0, len(p), 128):
        z = slice(j, j + 128)
        i = (p[z] + k[z])[:, None]
        s = (q[z] + m[z])[:, None]
        hit += int(
            ((i >= 2 * u) & (i < 2 * e) & (s >= 2 * v) & (s < 2 * f)).any(axis=1).sum()
        )
    return dict(
        printed_area=int(full.sum()),
        retained_area=int(kept.sum()),
        complete_boxes=int((valid & (full == kept)).sum()),
        centres=int(inside.sum()),
        valid_boxes=int(valid.sum()),
        excluded_boxes=int((~valid).sum()),
        cuts=len(p),
        on_box=hit,
    )


def contrast(x, js):
    vals = x[js].mean(1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return dict(
        net=int(x.sum()),
        gains=int((x > 0).sum()),
        losses=int((x < 0).sum()),
        mean=float(x.mean()),
        low=float(lo),
        high=float(hi),
    )


def totals(items):
    return {
        k: (
            sum(row[k] for row in items)
            if all(row[k] is not None for row in items)
            else None
        )
        for k in items[0]
    }


def summarize(rows, rng):
    n = len(rows)
    if n == 0:
        return {"n": 0}
    out = dict(n=n)
    js = rng.integers(0, n, size=(10000, n))
    for key in ARMS:
        measures = [r["scores"][key] for r in rows]
        a = totals(measures)
        a.pop("joules")
        for field in ("seconds", "prepare", "write"):
            a.pop(field)
        deltas = {}
        for ref in ("full", "small"):
            if ref != key:
                margin = np.array(
                    [
                        int(v["both"]) - int(r["scores"][ref]["both"])
                        for r, v in zip(rows, measures, strict=True)
                    ]
                )
                deltas[ref] = contrast(margin, js)
        out[key] = dict(
            counts=a, minus=deltas, geometry=totals([r["boxes"][key] for r in rows])
        )
    return out


def clocks(rows):
    if not rows:
        return {"n": 0}
    if any(q["reused"] for q in rows):
        raise ValueError("Incomplete clock panel")
    out = dict(n=len(rows))
    for key in ARMS:
        events = [
            {
                k: r["scores"][key][k]
                for k in (
                    "prepare",
                    "write",
                    "seconds",
                    "joules",
                    "decisions",
                    "positions",
                )
            }
            for r in rows
        ]
        out[key] = totals(events)
        if not isfinite(out[key]["seconds"]):
            raise ValueError("Invalid panel duration")
    return out


def aggregate(rows):
    if len(rows) != PAGES:
        raise ValueError("Cohort changed")
    changed = [r for r in rows if r["changed"]]
    novel = [r for r in rows if not r["overlap"]]
    rng = np.random.Generator(np.random.PCG64(SEED))
    all_scans = summarize(rows, rng)
    t = clocks(rows[:32])
    first_changed = clocks(changed[:32])
    a, b = all_scans["full"]["counts"], all_scans["light"]["counts"]
    eligible = len(changed) >= 24
    more = all_scans["paper"]["minus"]["full"]["low"] > 0
    cheaper = (
        all_scans["light"]["minus"]["full"]["low"] > -0.02
        and 5 * b["positions"] <= 4 * a["positions"]
        and t["light"]["seconds"] < t["full"]["seconds"]
    )
    return dict(
        all=all_scans,
        changed=summarize(changed, rng),
        novel=summarize(novel, rng),
        clock=t,
        changed_clock=first_changed,
        missing=sum(r["missing"] for r in rows),
        decision=dict(
            enough_changed=eligible,
            improved=more,
            recommend=eligible and more,
            saving=cheaper,
        ),
    )
