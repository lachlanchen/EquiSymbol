"""Score spatial binding only after closing every response in both languages."""

import sys
import numpy as np
from shapely.geometry import MultiPoint
from research.bilingual_evidence import access, statistics, metrics, study as est
from research.latent_return import study as prior
from . import study as s, seal, emit
from .study import c

SEEDS = {"all": 1200471, "en": 1200472, "zh": 1200473}
LEDGER = s.W / "scores.jsonl.gz"
RULES = ("independent", "separated")


def open_all(pin, previous):
    rows, pairs, records, b = seal.closed(pin)
    audit, guard = prior.read("recount", previous)
    shared = str(emit.previous.s.path("seal"))
    assert audit["verified"] and b[shared] == guard[shared]
    cases, truth, _, _, refs = access.pin(guard[str(est.path("seal"))], b[shared], True)
    for r, case in zip(rows, cases, strict=True):
        assert all(r[key] == case[key] for key in ("ordinal", "rgb", "language"))
    full = (
        b
        | guard
        | refs
        | s.bind(s.R / "score.py", est.R / "statistics.py", est.R / "metrics.py")
    )
    assert all(x.items() <= full.items() for x in (b, guard, refs))
    return pairs, records, truth, full


def evaluate(pair, rec, truth):
    a, b = (truth[i]["evidence"] for i in pair)
    poly = [
        MultiPoint(np.array(t, dtype=np.int64).reshape(4, 2)).convex_hull
        for t in (a, b)
    ]
    cache = {}

    def overlaps(box):
        k = tuple(box["box"])
        if k not in cache:
            cache[k] = [metrics.overlap(k, t)[0] for t in (a, b)]
        return cache[k]

    grades = {}
    for mode, arms in rec["arms"].items():
        grades[mode] = {
            kind: None
            if emissions is None
            else [*overlaps(emissions[0]), *overlaps(emissions[1])]
            for kind, emissions in arms.items()
        }
    return dict(
        ordinals=pair,
        rgb=rec["turns"][0]["rgb"],
        language=rec["language"],
        separate=poly[0].intersection(poly[1]).area == 0,
        same_region=poly[0].equals(poly[1]),
        same_answer=truth[pair[0]]["answer"] == truth[pair[1]]["answer"],
        arms=grades,
    )


def events(values):
    if values is None:
        values = [0.0] * 4
    a, b, c, d = [int(v >= 0.5) for v in values]
    return dict(
        both=a * d,
        one=int(a + d == 1),
        neither=(1 - a) * (1 - d),
        hits=a + d,
        cross=b * c,
        cross_one=int(b + c == 1),
        cross_neither=(1 - b) * (1 - c),
        cross_hits=b + c,
        strict=a * d * (1 - b) * (1 - c),
        both_orders=a * b * c * d,
    )


def contrasts():
    for name in seal.MODES:
        for metric in ("both", "hits", "strict"):
            yield (
                f"{name}_separation_{metric}",
                (name, "separated", metric),
                (name, "independent", metric),
            )
        for rule in RULES:
            yield f"{name}_{rule}_binding", (name, rule, "both"), (name, rule, "cross")
    for rule in RULES:
        yield f"reply_{rule}", ("corrected", rule, "both"), ("exchanged", rule, "both")


def group(rows, seed=None):
    n = len(rows)
    out = dict(
        pairs=n,
        photos=len({r["rgb"] for r in rows}),
        same_answer=sum(r["same_answer"] for r in rows),
        same_region=sum(r["same_region"] for r in rows),
    )
    if not rows:
        return out
    tables = {}
    data = {}
    for m in seal.MODES:
        tables[m] = {}
        for k in RULES:
            v = {}
            vals = [r["arms"][m][k] for r in rows]
            scores = [events(z) for z in vals]
            for label in scores[0]:
                raw = np.array([e[label] for e in scores], dtype="i8")
                v[label] = int(raw.sum())
                data[m, k, label] = raw
            assert v["both"] + v["one"] + v["neither"] == n
            v.update(
                no_return=vals.count(None),
                both_rate=v["both"] / n,
                hit_rate=v["hits"] / (2 * n),
            )
            tables[m][k] = v
    pairs = {}
    matrix = []
    for label, left, right in contrasts():
        diff = data[left] - data[right]
        unit = 2 if left[2] == "hits" else 1
        pairs[label] = dict(
            gains=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
            ties=int((diff == 0).sum()),
            delta=float(diff.mean() / unit),
        )
        matrix.append(diff.astype("d") / unit)
    if seed is not None:
        limits = statistics.rolled(
            np.column_stack(matrix), [r["rgb"] for r in rows], seed
        )
        for term, (low, h) in zip(pairs.values(), limits.T, strict=True):
            term.update(low=float(low), high=float(h))
    return out | dict(counts=tables, contrasts=pairs)


def main(pin, previous):
    t = s.begin("result")
    pairs, records, truth, b = open_all(pin, previous)
    ledger = c.rows(
        LEDGER, (evaluate(p, r, truth) for p, r in zip(pairs, records, strict=True))
    )
    measured = list(c.consume(LEDGER, ledger))
    tables = {}
    for lang, seed in SEEDS.items():
        selection = [r for r in measured if lang in ("all", r["language"])]
        tables[lang] = group(selection, seed) | dict(
            distinct=group([r for r in selection if r["separate"]]),
            overlapping=group([r for r in selection if not r["separate"]]),
        )
    gates = {}
    for mode in ("question", "corrected"):
        gates[mode] = all(
            g["photos"] >= 30
            and g["contrasts"][mode + "_separation_both"]["low"] > 0
            and g["contrasts"][mode + "_separated_binding"]["low"] > 0
            and g["contrasts"][mode + "_separation_hits"]["delta"] >= 0
            for g in (tables["en"], tables["zh"])
        )
    s.publish(
        "result",
        t,
        b,
        seal=pin,
        previous=previous,
        ledger=ledger,
        tables=tables,
        gates=gates,
        threshold=0.5,
        seeds=SEEDS,
        repetitions=10000,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
