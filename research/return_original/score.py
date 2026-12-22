"""Compare joint correctness of writing and returned image at fixed writing."""

from __future__ import annotations
from statistics import median
import sys
from research.bilingual_evidence import (
    study as est,
    access,
    metrics,
    statistics as stats,
    result as prior,
)
from . import emit, seal, study as s
from .study import c

SEEDS = {"all": 1200474, "en": 1200475, "zh": 1200476}
ARM = emit.ARMS
PAIRS = [("original", k) for k in ARM if k != "original"]
FILE = s.W / "graded.jsonl.gz"


def entry(r, case):
    assert all(case[k] == r[k] for k in ("ordinal", "rgb", "donor"))
    assert (
        case["visible"] == r["present"]
        and case["donor_visible"] == r["foreign_present"]
    )
    writer = case["arms"]["combined"]
    assert all(r["arms"]["initial"][k] == writer[k] for k in ("box", "glyph"))
    common = {k: writer[k] for k in ("text", "complete", "stop")}
    these = {
        k: dict(box=row["box"], glyph=row["glyph"], **common)
        for k, row in r["arms"].items()
    }
    return dict(
        ordinal=r["ordinal"], rgb=r["rgb"], language=case["language"], arms=these
    )


def open_all(pin, previous):
    rows, grids, log, meta, b = seal.closed(pin)
    audit, hold = s.prior.read("recount", previous)
    leader, more = s.prior.read("result", audit["result"])
    assert (
        audit["exact_geometry_agrees"] and leader["which"] == audit["study"] == "field"
    )
    assert leader["field"] == meta["field"]
    cases, truth, series, dense, extra = access.pin(
        leader["fixed"], leader["field"], True
    )
    assert grids == dense
    answers = []
    for r, a, q in zip(rows, log, cases, strict=True):
        assert q["language"] == r["language"]
        answers.append(entry(a, q))
    info, tr = s.read("fit", meta["fit"])
    package = (
        b
        | hold
        | more
        | extra
        | tr
        | s.bind(s.R / "score.py", *[est.R / k for k in prior.CODE])
    )
    assert all(a.items() <= package.items() for a in (b, hold, more, extra, tr))
    sizes = access.sizes(series, dense, True)
    sizes.update(second=info["parameters"], full=sizes["combined"] + info["parameters"])
    return answers, truth, log, leader, package, sizes, series[0], dense


def performance(log):
    stats = {}
    for k in ARM:
        values = [v["arms"][k] for v in log]
        dense = [v for v in values if v["dense"] is not None]

        def counts(seq):
            return dict(
                n=len(seq),
                ns=sum(e["ns"] for e in seq),
                median_ns=median([e["ns"] for e in seq]) if seq else None,
                visited=sum(e["visited"] for e in seq),
                padded=sum(e["padded"] for e in seq),
            )

        stats[k] = dict(
            **counts(values),
            eligible=sum(x["sites"] for x in log),
            active=sum(
                x["sites"] for x, z in zip(log, values, strict=True) if z["rechecked"]
            ),
            nonempty=sum(int(z["rechecked"]) for z in values),
            shortcut=counts(dense),
            exhaustive=counts([e["dense"] for e in dense]),
        )
    return stats


def table(data, k, seed):
    rows = [r for r in data if k == "all" or r["language"] == k]
    totals = stats.summaries(rows, ARM)
    contrasts = stats.contrasts(rows, PAIRS, seed)
    return dict(
        n=len(rows),
        photos=len({r["rgb"] for r in rows}),
        draws=10000,
        seed=seed,
        totals=totals,
        contrasts=contrasts,
    )


def gates(tables):
    choices = {
        k: all(
            tables[tag]["contrasts"]["original/" + k]["joint"]["low"] > 0.0
            for tag in ("en", "zh")
        )
        for _, k in PAIRS
    }
    scores = tables["all"]["totals"]
    clc = scores["original"]["mean"]["clc"] >= scores["initial"]["mean"]["clc"]
    return dict(
        both_languages=choices,
        combined_not_lower=clc,
        recommend=bool(clc and choices["initial"] and choices["exchanged"]),
        learned=choices["frozen"],
        resolution=choices["reduced"],
    )


def main(pin, previous):
    t = s.begin("result")
    data, truth, log, prior_doc, b, size, writer, dense = open_all(pin, previous)
    for item, gt in zip(data, truth, strict=True):
        item["grade"] = metrics.grade(item, gt)
    tables = {}
    for tag, seed in SEEDS.items():
        block = table(data, tag, seed)
        assert (
            block["totals"]["initial"] == prior_doc["tables"][tag]["totals"]["combined"]
        )
        tables[tag] = block
    official = metrics.evaluate(truth, data, ARM, where=s.W)
    err = prior.validate(official, tables["all"])
    result = gates(tables)
    costs = dict(
        second=performance(log),
        shared_ns=sum(v["shared_ns"] for v in log),
        original_writer_s=writer["timing"],
        original_field_s=dense["timing"],
    )
    print("registered", result, flush=True)
    s.publish(
        "result",
        t,
        b,
        seal=pin,
        previous=previous,
        field=prior_doc["field"],
        fixed=prior_doc["fixed"],
        measured=costs,
        parameters=size,
        tables=tables,
        gates=result,
        official=official,
        max_published_diff=err,
        grades=c.rows(FILE, data),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
