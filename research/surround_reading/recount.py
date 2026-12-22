"""Recompute raw spellings, overlaps and photograph intervals independently."""

from __future__ import annotations
import math
import sys

import numpy as np
from research.word_binding import recount as optical
from research.glyph_reentry import recount as earlier
from . import result as primary, study as s
from .study import c


def pairs(rows, refs):
    pictures = {}
    for i, ref in enumerate(refs):
        pictures.setdefault(ref["image_id"], []).append(i)
    pairs = []
    for ids in pictures.values():
        selections = [
            (a, b)
            for b in ids
            for a in ids
            if a < b
            and refs[a]["name"] != refs[b]["name"]
            and earlier.ratio(refs[a]["box"], refs[b]["box"]) == 0
        ]
        if selections:
            pairs.append(selections[0])
    out = {}
    for tag in rows[0]["arms"]:
        both, wrong = 0, 0
        for a, b in pairs:
            hits = [
                [
                    earlier.ratio(rows[i]["arms"][tag]["box"], refs[j]["box"]) >= 0.5
                    for j in (a, b)
                ]
                for i in (a, b)
            ]
            both += int(hits[0][0] and hits[1][1])
            wrong += int(hits[0][1] and hits[1][0])
        out[tag] = dict(both=both, reversed=wrong)
    return dict(n=len(pairs), arms=out)


def summary(items):
    out = {}
    for name in ("all", "short", "unseen", "narrow"):
        arm = {}
        group = [r for r in items if name == "all" or r[name]]
        for k in group[0]["outcomes"]:
            outcomes = [e["outcomes"][k] for e in group]
            arm[k] = {
                j: sum(int(t[j]) for t in outcomes)
                for j in ("joint", "hit", "finished", "exact")
            } | {"iou": math.fsum(t["iou"] for t in outcomes) / len(group)}
        out[name] = dict(
            n=len(group), images=len(set(e["image"] for e in group)), arms=arm
        )
    return out


def paired(items, draws=10000):
    # Each column is one prespecified contrast, each row one pictured question.
    ix = {}
    membership = [ix.setdefault(d["image"], len(ix)) for d in items]
    columns = {}
    for name in (
        "marks",
        "interior",
        "neighbourhood",
        "photograph",
        "difference",
        "rotated",
        "erased",
        "exchanged",
        "prior",
    ):
        for m in ("iou", "hit", "joint", "exact"):
            all_fit = []
            for i in s.SEEDS:
                left = str(i) + "/separation"
                right = "prior" if name == "prior" else str(i) + "/" + name
                vals = [
                    float(t["outcomes"][left][m]) - float(t["outcomes"][right][m])
                    for t in items
                ]
                columns[f"{i}/{name}/{m}"] = vals
                all_fit.append(vals)
            columns[f"mean/{name}/{m}"] = np.mean(all_fit, axis=0)
    matrix = np.column_stack(list(columns.values()))
    gen = np.random.Generator(np.random.PCG64(1200454))
    counted = []
    for start in range(0, draws, 91):
        weights = np.zeros((min(draws - start, 91), len(ix)), np.int32)
        indices = gen.integers(0, len(ix), size=weights.shape)
        np.add.at(weights, (np.arange(len(weights))[:, None], indices), 1)
        w = weights[:, membership].astype(np.float64)
        counted.append((w @ matrix) / w.sum(axis=1, keepdims=True))
    out = {}
    for key, samples in zip(columns, np.vstack(counted).T, strict=True):
        low, high = np.quantile(samples, [0.025, 0.975]).tolist()
        vals = columns[key]
        out[key] = dict(
            low=low,
            high=high,
            delta=math.fsum(vals) / len(vals),
            wins=int(np.count_nonzero(np.asarray(vals) > 0)),
            losses=int(np.count_nonzero(np.asarray(vals) < 0)),
        )
    return out


def verify(results, comp, params):
    def check(prefix):
        return (
            min(
                comp[prefix + "/" + a + "/" + m]["low"]
                for a in ("marks", "photograph", "rotated")
                for m in ("joint", "hit")
            )
            > 0
        )

    law = all(
        comp["mean/" + k + "/hit"]["low"] > 0
        for k in ("interior", "neighbourhood", "difference")
    )
    first = results["all"]["arms"]["1200454/separation"]
    return dict(
        local=check("mean"),
        law=check("mean") and law,
        first_local=check("1200454"),
        ahead=min(first["hit"] - 908, first["joint"] - 632) > 0,
        size=params["full"] / params["total"] > 100,
    )


def main(pin):
    t = s.start("recount", False)
    rec, b = s.read("result", pin)
    originals, refs, preceding, deps = primary.access(rec["seal"])
    got = []
    for item, ref, old in zip(originals, refs, preceding, strict=True):
        assert item["id"] == ref["id"] and old["image"] == ref["rgb"]
        credit = {k: optical.mark(a, ref) for k, a in item["arms"].items()}
        credit["prior"] = old["views"]["intact"]["selection"]
        got.append(
            dict(
                ordinal=item["ordinal"],
                image=item["rgb"],
                short=old["short"],
                narrow=old["narrow"],
                unseen=old["unseen"],
                outcomes=credit,
            )
        )
    saved = c.consume(s.W / primary.LEDGER, rec["ledger"])
    worst = max(earlier.compare(x, y) for x, y in zip(got, saved, strict=True))
    data = summary(got)
    comp = paired(got)
    actual = pairs(originals, refs)
    final = verify(data, comp, rec["parameters"])
    fields = dict(contrasts=comp, groups=data, pairs=actual, decisions=final)
    worst = max(worst, earlier.compare(fields, {k: rec[k] for k in fields}))
    assert len(comp) == 144 and len(got) == 1584
    print(len(comp), worst, final, flush=True)
    s.publish(
        "recount",
        t,
        b
        | deps
        | s.bind(
            s.R / "recount.py", s.base.R / "recount.py", s.base.optics.R / "recount.py"
        ),
        result=pin,
        passed=True,
        decisions=len(got) * 27,
        intervals=len(comp),
        pairs=actual["n"],
        max_drift=worst,
        gates=final,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
