"""Analyze the paired cost tables without an optimizer, a camera or a new reply."""

import math
import sys
from time import perf_counter

import numpy as np

from research.glyph_law import source as s
from research.glyph_law.source import ARMS, LANG, CORPORA, read, write, sha
from research.stream_exam_kit import load_rows

SEED = 8126097
N = 10000
TIE = 1e-4
RESULT = s.PUBLIC / "result.json"
CONTRASTS = (("shared", "dense"), ("ahead", "shared"), ("ahead", "detached"), ("ahead", "displaced"))
PRIMARY = ("loss", "gain")


def costs(table, unit):
    cells = sum(len(t["program"]) for t in unit["targets"])
    n = cells + 2
    stats = dict(
        cells=cells,
        decisions=n,
        stops=2,
        aliases=sum(sum(t["aliases"]) for t in unit["targets"]),
        outside=sum(sum(t["outside"]) for t in unit["targets"]),
    )
    for phase, index in (("own", (0, 3)), ("other", (1, 2))):
        views = [table[j] for j in index]
        aa = math.fsum(v for r in views for v in r["action"])
        ii = math.fsum(v for r in views for v in r["ink"])
        first = math.fsum(r["ink"][0] for r in views)
        begin = math.fsum(r["action"][0] for r in views)
        stop = math.fsum(r["action"][-1] for r in views)
        unseen = math.fsum(
            v
            for r, y in zip(views, unit["targets"], strict=True)
            for v, keep in zip(r["ink"], y["outside"], strict=True)
            if keep
        )
        stats.update(
            {
                phase + "_" + k: v
                for k, v in dict(
                    ink=ii,
                    action=aa,
                    first_ink=first,
                    first_action=begin,
                    stop=stop,
                    outside_ink=unseen,
                    bits=aa + ii,
                ).items()
            }
        )
    delta = stats["other_bits"] - stats["own_bits"]
    stats.update(
        correct=int(delta > TIE),
        wrong=int(delta < -TIE),
        tie=int(abs(delta) <= TIE),
        loss=stats["own_bits"] / n,
        gain=delta / n,
    )
    return stats


def summary(records):
    totals = {k: math.fsum(r[k] for r in records) for k in records[0] if k not in PRIMARY}
    for k in ("cells", "decisions", "stops", "aliases", "outside", "correct", "tie", "wrong"):
        totals[k] = int(totals[k])
    assert totals["correct"] + totals["tie"] + totals["wrong"] == len(records)
    n = totals["decisions"]

    def gain(k, d):
        return (totals["other_" + k] - totals["own_" + k]) / d if d else None

    return dict(
        units=len(records),
        totals=totals,
        loss_per_decision=totals["own_bits"] / n,
        gain_per_decision=gain("bits", n),
        action_contribution=gain("action", n),
        ink_contribution=gain("ink", n),
        first_ink_gain=gain("first_ink", totals["stops"]),
        first_action_gain=gain("first_action", totals["stops"]),
        stop_gain=gain("stop", totals["stops"]),
        outside_ink_gain=gain("outside_ink", totals["outside"]),
    )


def intervals(v):
    # Shape (replicates plus original, writers, measures).
    def info(a):
        def one(series):
            lower, upper = np.quantile(series[1:], [0.025, 0.975])
            return dict(point=float(series[0]), lower=float(lower), upper=float(upper))

        return {k: one(a[:, j]) for j, k in enumerate(PRIMARY)}

    def take(k):
        return v[:, ARMS.index(k)]

    return dict(
        models={k: info(take(k)) for k in ARMS},
        contrasts={a + "_minus_" + b: info(take(a) - take(b)) for a, b in CONTRASTS},
    )


def comparison(data, trials=N):
    rng = np.random.Generator(np.random.PCG64(SEED))
    estimates = {}
    samples = []
    for c in CORPORA:
        n = len(data[c, LANG[0]][ARMS[0]])
        at = rng.integers(n, size=(trials, n))
        for lang in LANG:
            panel = data[c, lang]
            scores = np.asarray(
                [[[r[k] for k in PRIMARY] for r in panel[arm]] for arm in ARMS]
            ).transpose(1, 0, 2)
            assert scores.shape == (n, len(ARMS), 2) and np.isfinite(scores).all()
            replicates = np.concatenate(
                [scores.mean(0, keepdims=True)]
                + [scores[ix].mean(1) for ix in np.array_split(at, max(1, trials // 100))]
            )
            estimates[c + "_" + lang] = intervals(replicates)
            samples.append(replicates)
    macro = intervals(np.mean(samples, axis=0))
    association = {a: all(t["models"][a]["gain"]["lower"] > 0 for t in estimates.values()) for a in ARMS}
    wins = {
        c: (
            macro["contrasts"]["ahead_minus_" + c]["gain"]["lower"] > 0
            and macro["contrasts"]["ahead_minus_" + c]["loss"]["point"] <= 0
        )
        for c in ("detached", "displaced")
    }
    return dict(
        strata=estimates,
        macro=macro,
        association=association,
        ahead_vs=wins,
        ahead_passes=all(wins.values()),
    )


def published_free(blocks):
    index = {r["id"]: r for r in load_rows(s.ref.LEDGER, read(s.ref.RESULT)["file"])}
    assert len(index) == 2048
    values = {}
    for (c, lang), units in blocks.items():
        ids = [r["id"] for unit in units for r in unit["targets"]]
        whole = [i for i, r in index.items() if (r["corpus"], r["direction"]) == (c, lang)]
        assert len(whole) == 512 and set(ids) <= set(whole) and len(set(ids)) == len(ids)

        def averages(sample):
            return {
                a: math.fsum(index[i]["outputs"][a]["grades"]["ended_chrf"] for i in sample)
                / len(sample)
                for a in ARMS
            }

        values[c + "_" + lang] = dict(n=len(ids), retained=averages(ids), all=averages(whole))
    return values


def collect(original, future, freeze, *signals):
    start = perf_counter()
    root = s.src.bounds(8, False)
    if RESULT.exists():
        raise FileExistsError(RESULT)
    pins = dict(zip(ARMS, signals, strict=True))
    inputs = s.qualify(original, future, freeze)
    _, reports, _, _, binding = inputs
    blocks, counts = s.prepared(inputs)
    data = {k: {} for k in blocks}
    for arm, pin in pins.items():
        if not pin or sha(s.record(arm)) != pin:
            raise ValueError("Missing or changed scoring seal")
        doc = read(s.record(arm))
        assert doc["arm"] == arm and doc["panels"] == counts and doc["binding"] == binding
        for field in ("release", "model", "parameters"):
            assert doc[field] == reports[arm][field]
        s.emit.limits(doc["cost"])
        assert doc["cost"]["wall_seconds"] < 3600 and doc["n"] == sum(map(len, blocks.values()))
        assert [(r["corpus"], r["direction"]) for r in doc["checks"]] == list(blocks)
        tables = iter(s.check_rows(arm, doc["file"], blocks))
        for group, units in blocks.items():
            data[group][arm] = [costs(next(tables), u) for u in units]
        assert next(tables, None) is None
    details = {
        c + "_" + lang: {a: summary(v) for a, v in series.items()} for (c, lang), series in data.items()
    }
    measures = comparison(data)
    free = published_free(blocks)
    used = s.src.receipt(root, start)
    assert used["seconds"] < 3600 and not used["swap_bytes"]
    write(
        RESULT,
        dict(
            code=sha(__file__),
            binding=binding,
            pins=pins,
            counts=counts,
            seed=SEED,
            draws=N,
            tie=TIE,
            groups=details,
            free_ended_chrf=free,
            **measures,
            cost=used,
        ),
    )
    print("terminal", sha(RESULT), measures["association"], measures["ahead_passes"], flush=True)


if __name__ == "__main__":
    collect(*sys.argv[1:])
