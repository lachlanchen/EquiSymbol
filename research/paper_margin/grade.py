"""Measure the location and foreground of the same original quotations."""

from collections import defaultdict
import sys
import numpy as np
from research.press_test import grade as earlier
from research.press_test.seal import open_image
from research.glyph_measure import grade as previous
from . import study as s, seal, reserve
from .study import c, g
from .write import w

TABLE = "observations.gz"
LEVELS = ("hit", "faithful")
COMPARE = (
    ("flow", "original"),
    ("crop", "original"),
    ("frame", "original"),
    ("flow", "older"),
    ("crop", "older"),
    ("frame", "older"),
    ("crop", "flow"),
    ("frame", "flow"),
    ("frame", "crop"),
)


class Pixels:
    def __init__(self, image, layout, passage):
        gray = np.asarray(image.convert("L"))
        self.ink = gray < 168
        owner = np.full(gray.shape, len(layout), np.int32)
        for i, (x, y, r, b) in enumerate(
            np.ceil(np.asarray(layout, dtype=float) - 0.5).astype(np.int64)
        ):
            if not passage[i].isspace():
                owner[y:b, x:r] = i
        self.owner = owner
        self.n = len(layout)
        self.total = np.bincount(owner[self.ink], minlength=self.n + 1)

    def observe(self, boxes, sites):
        mask = np.zeros(self.ink.shape, dtype=bool)
        for x, y, r, b in boxes:
            mask[y:b, x:r] = True
        area = int(mask.sum())
        mask &= self.ink
        selected = np.bincount(self.owner[mask], minlength=self.n + 1)
        sent = int(selected.sum())
        pairs = [
            (int(selected[a:b].sum()), int(self.total[a:b].sum())) for a, b in sites
        ]
        faithful = int(any(n > 0 and h * 100 >= 98 * max(sent, n) for h, n in pairs))
        return dict(area=area, sent=sent, ink=pairs, faithful=faithful)


def matched(out, data, items):
    old = g.read("reservation", s.RESERVE)
    gold = g.rows(old, g.GOLD)
    assert len(gold) == 2 * g.N
    for r in gold:
        r["areas"]["border"] = reserve.shifted(r["areas"]["jpeg"])
    gold.extend(s.rows(data, g.GOLD))
    assert len(gold) == len(items)
    return gold


def readings(out, data, items):
    gold = matched(out, data, items)
    with s.photos(data) as picture:
        for item, q, panel in seal.fold(out, items):
            ref = gold[item["i"]]
            assert ref["id"] == item["id"] and ref["panel"] == item["panel"]
            passage = ref["passage"]
            key = next(v for v in ref["questions"] if v["id"] == q["id"])
            assert key["q"] == q["q"]
            for form, methods in panel.items():
                area = ref["areas"][form]
                pixels = Pixels(open_image(picture(item, form)), area, passage)
                seen = {}
                for name in s.ALL:
                    r = methods[name]
                    x = earlier.gloss(passage, area, key, r)
                    ink = pixels.observe(r["boxes"], key["sites"])
                    if name.startswith("crop"):
                        base = seen["flow" + name[-1]]
                        assert ink["area"] <= base["area"]
                        assert all(
                            ink[k] == base[k] for k in ("ink", "sent", "faithful")
                        )
                    seen[name] = ink
                    yield dict(
                        arm=name,
                        form=form,
                        panel=item["panel"],
                        i=item["i"],
                        prompt=q["id"],
                        response=r["files"],
                        **x,
                        **ink,
                        **previous.align(passage, area, r),
                    )
            if item["i"] % 24 == 23:
                print(item["i"] + 1, flush=True)


def counts(records):
    out = {}
    signals = {}
    n = len(records["original", "grid"]) // 2
    for (arm, form), rows in records.items():
        assert len(rows) == 2 * n
        stats = {
            k: sum(x[k] for x in rows)
            for k in (
                "hit",
                "first",
                "support",
                "complete",
                "valid",
                "duplicates",
                "unmapped",
                "orphan",
                "faithful",
                "area",
                "sent",
                "mapped",
                "count",
                "visible",
                "cells",
            )
        }
        stats["hit_area"] = sum(x["area"] for x in rows if x["faithful"])
        stats["f1"] = sum(x["ordered"] for x in rows) / (2 * n)
        stats["seconds"] = sum(x["seconds"] + x["frame"] for x in rows)
        stats["median"] = float(np.median([x["seconds"] + x["frame"] for x in rows]))
        for measure in (*LEVELS, "support"):
            key = arm + "/" + form + "/" + measure
            ok = np.asarray([q[measure] for q in rows], int).reshape(-1, 2).min(1)
            signals[key] = ok
            stats[measure + "_pairs"] = int(ok.sum())
        out[arm + "/" + form] = stats
    for arm in s.ALL:
        for measure in (*LEVELS, "support"):
            signals[arm + "/four/" + measure] = np.minimum(
                signals[arm + "/serif/" + measure], signals[arm + "/jpeg/" + measure]
            )
    for k in ("flow", "crop", "frame"):
        for f in (*s.FORMS, "four"):
            for m in (*LEVELS, "support"):
                a = "/" + f + "/" + m
                signals[k + a] = 0.5 * (signals[k + "1" + a] + signals[k + "2" + a])
    draws = np.random.default_rng(s.SEED).integers(n, size=(s.DRAWS, n))
    paired = {}
    for x, y in COMPARE:
        for metric in LEVELS:
            a, b = (signals[k + "/four/" + metric] for k in (x, y))
            diff = a - b
            values = diff[draws].mean(axis=1)
            paired[x + "-" + y + "/" + metric] = dict(
                estimate=float(diff.mean()),
                interval=np.quantile(values, [0.025, 0.975]).tolist(),
                gain=int((diff > 0).sum()),
                loss=int((diff < 0).sum()),
            )
    return dict(
        n=n,
        results=out,
        counts={k: float(v.sum()) for k, v in signals.items()},
        paired=paired,
    )


def select(new, lock):
    status = {}
    for k in ("frame", "crop"):

        def better(other, metric):
            return new["paired"][k + "-" + other + "/" + metric]["interval"][0] > 0

        bands = {
            q + "_" + m: better(q, m) for q in ("original", "older") for m in LEVELS
        }
        bands["location"] = better("flow", "hit")
        votes = new["counts"]
        bands["four"] = votes[k + "1/four/hit"] * 3 >= new["n"]
        bands["book"] = votes[k + "1/book/hit"] + 2 >= votes["original/book/hit"]
        bands["grid"] = lock["grids"] * len(s.ALL) * len(s.FORMS) == lock["calls"]
        bands["verified"] = bool(
            lock["verified"] and lock["completed"] == lock["calls"]
        )
        if k == "frame":
            bands["border"] = all(
                d[k + which]["same"] == d["original"]["completed"]
                and d[k + which]["same"] == d[k + which]["completed"]
                for d in lock["borders"].values()
                for which in "12"
            )
        else:
            bands["fixed"] = lock["identical_proposals"] * 4 == lock["calls"]
        status[k] = dict(tests=bands, qualified=all(bands.values()))
    return dict(
        tests=status,
        eligible=next(
            (k + "1" for k in ("frame", "crop") if status[k]["qualified"]), None
        ),
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.path("seal"),
        s.R / "grade.py",
        s.R / "reserve.py",
        s.R / "seal.py",
        s.R / "write.py",
        g.R / "grade.py",
        s.base.R / "grade.py",
    )
    lock = s.read("seal", pin)
    assert lock["verified"]
    out, data, items = seal.inputs(lock["write"])
    assert out["files"] == lock["files"]
    s.asset(out, w.PACK)
    rows = list(readings(out, data, items))
    assert len(rows) == lock["calls"]
    buckets = {k: defaultdict(list) for k in s.PANELS}
    for x in rows:
        buckets[x["panel"]][(x["arm"], x["form"])].append(x)
    results = {k: counts(values) for k, values in buckets.items()}
    decision = select(results["next"], lock)
    print(decision, flush=True)
    files = {TABLE: c.rows(s.W / TABLE, rows)}
    s.finish(
        "result",
        t,
        b,
        seal=pin,
        files=files,
        panels=results,
        decision=decision,
        seed=s.SEED,
        draws=s.DRAWS,
        rows=len(rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
