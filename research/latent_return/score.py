"""Compare every quotation after full output closure and separate fine and coarse failures."""

from __future__ import annotations
from zipfile import ZipFile
import sys
import numpy as np
from research.bilingual_evidence import (
    access,
    frame,
    statistics as stats,
    metrics,
    study as est,
)
from research.accepted_ink import study as previous, targets, score as ledger
from . import emit, seal, fit, study as s
from .study import c

SEED = {"all": 1200464, "en": 1200465, "zh": 1200466}
GRADES = s.W / "grades.jsonl.gz"
METRICS = ("hit", "overlap")
NAMES = (*emit.ARMS, "large")


def open_all(pin, compared):
    meta, h, rows = seal.close(pin)
    assets, b = fit.fitted(meta["fit"])
    check, guard = previous.read("recount", compared)
    summary, more = previous.read("result", check["result"])
    assert (
        check["verified"]
        and guard[str(emit.previous.s.path("seal"))] == meta["previous"]
    )
    cases, truth, series, dense, refs = access.pin(
        guard[str(est.path("seal"))], meta["previous"], True
    )
    sources, again, chain = emit.previous.closed(meta["previous"])
    assert dense == again
    measured = c.consume(ledger.GRADES, summary["grades"])
    aux = []
    for r, case, item in zip(rows, cases, measured, strict=True):
        frame.aligned(r, item)
        assert (r["ordinal"], r["language"], r["rgb"], r["donor"]) == (
            case["ordinal"],
            case["language"],
            case["rgb"],
            case["donor"],
        )
        assert r["arrays"] == item["arrays"]
        aux.append(
            dict(
                available=item["available"],
                reference=case["arms"]["original_combined"],
                peak=bool(item["grade"]["peak"]["forced"]),
            )
        )
    count = access.sizes(series, dense, True)
    count["new"] = assets["combined"]
    count["head"] = assets["parameters"]
    count["ratio"] = count["writer"] / count["new"]
    add = s.bind(
        s.R / "score.py",
        "research/accepted_ink/score.py",
        "research/accepted_ink/targets.py",
        est.R / "access.py",
        est.R / "metrics.py",
        est.R / "statistics.py",
    )
    pack = h | b | guard | more | refs | chain | add
    assert all(d.items() <= pack.items() for d in (h, b, guard, more, refs, chain, add))
    return rows, truth, aux, count, pack, (sources, again, meta)


def evaluate(row, item, extra, d):
    seen = {}

    def physical(rect):
        key = tuple(rect)
        if key not in seen:
            q = metrics.overlap(key, item["evidence"])[0]
            seen[key] = dict(hit=int(q >= 0.5), overlap=q)
        return seen[key]

    grade = {name: physical(a["box"]) for name, a in row["arms"].items()}
    grade["large"] = physical(extra["reference"]["box"])
    assert bool(grade["eye"]["hit"]) == extra["peak"]
    q = d["blank"].astype(np.float64) + d["question"]
    reps = emit.m.representatives(d["ids"], q)
    acceptable, _ = targets.accepted(d["boxes"], item["evidence"])
    possible = bool(acceptable.any())
    if "boxes" not in row["replayed_changes"]:
        assert extra["available"] == possible
    kept = bool(acceptable[reps].any())
    best = int(grade["predict"]["hit"])
    for name in emit.ARMS:
        ix = row["arms"][name]["choice"]
        assert grade[name]["hit"] == int(acceptable[ix])
    if not row["arms"]["predict"]["rounded_tie"]:
        assert not best or kept
    return grade, dict(
        proposal=possible,
        representative=kept,
        hits=int(acceptable.sum()),
        remaining=int(acceptable[reps].sum()),
        groups=len(reps),
    )


def diagnose(rows):
    m = np.asarray(
        [
            [
                r["limits"]["proposal"],
                r["limits"]["representative"],
                bool(r["grade"]["predict"]["hit"]),
            ]
            for r in rows
        ]
    )
    a, b, d = m.T
    return dict(
        available=int(a.sum()),
        achievable=int(b.sum()),
        hit=int(d.sum()),
        no_proposal=int((~a & ~d).sum()),
        local=int((a & ~b & ~d).sum()),
        global_error=int((b & ~d).sum()),
        rounded_exception=int((~b & d).sum()),
    )


def describe(rows, seed):
    def vector(k, m):
        return np.asarray([r["grade"][k][m] for r in rows], dtype=np.float64)

    keys = [(k, v) for k in NAMES[1:] for v in METRICS if v in rows[0]["grade"][k]]
    assert emit.ARMS[0] == "predict"
    photos = [r["rgb"] for r in rows]
    raw = np.column_stack([vector("predict", v) - vector(k, v) for k, v in keys])
    lo, hi = stats.rolled(raw, photos, seed)
    comparisons = {}
    for j, (k, v) in enumerate(keys):
        d = raw[:, j]
        comparisons.setdefault(k, {})[v] = dict(
            delta=float(d.mean()),
            low=float(lo[j]),
            high=float(hi[j]),
            plus=int((d > 0).sum()),
            minus=int((d < 0).sum()),
            equal=int((d == 0).sum()),
            positive=float(d[d > 0].sum()),
            negative=float(d[d < 0].sum()),
        )
    return dict(
        n=len(rows),
        photographs=len(set(photos)),
        seed=seed,
        draws=10000,
        limits=diagnose(rows),
        comparisons=comparisons,
        arms={
            k: dict(
                hits=int(vector(k, "hit").sum()),
                overlap=float(vector(k, "overlap").mean()),
            )
            for k in NAMES
        },
    )


def gates(groups, params):
    def beats(names, bar=0):
        return all(
            groups[k]["comparisons"][x]["hit"]["low"] > bar
            for k in ("en", "zh")
            for x in names.split()
        )

    improvement = beats("eye exchanged")
    return dict(
        improvement=improvement,
        prediction=improvement and beats("direct other"),
        direction=improvement and beats("direct other reverse"),
        scene=improvement and beats("no_scene rotated"),
        size_and_overlap=params["ratio"] >= 100 and beats("large", -0.03),
    )


def main(pin, compared):
    t = s.begin("result")
    rows, truth, aux, params, h, (sources, dense, meta) = open_all(pin, compared)
    batches = emit.batches(sources, dense)
    with ZipFile(c.check(emit.CHANGES, meta["changes"])) as z:
        for r, item, extra, (source, _, raw) in zip(
            rows, truth, aux, batches, strict=True
        ):
            frame.aligned(r, source)
            r["grade"], r["limits"] = evaluate(r, item, extra, emit.amend(r, raw, z))
    groups = {}
    for k, seed in SEED.items():
        selected = [r for r in rows if k == "all" or r["language"] == k]
        groups[k] = describe(selected, seed)
        print(k, len(selected), groups[k]["limits"], flush=True)
    pin_rows = c.rows(GRADES, rows)
    s.publish(
        "result",
        t,
        h,
        seal=pin,
        previous=compared,
        grades=pin_rows,
        parameters=params,
        tables=groups,
        gates=gates(groups, params),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
