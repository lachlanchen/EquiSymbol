"""All bilingual questions. No complete target bank before all three prediction seals."""

import sys
from collections import Counter
import numpy as np

from research.bilingual_evidence import (
    access,
    statistics as stats,
    metrics,
    result as old,
    study as est,
)
from research.conditional_ink import study as dense
from . import seal, decision, study as s
from .study import c

PAIRS = (
    ("return", "combined"),
    ("return", "map"),
    ("return", "constant"),
    ("return", "exchanged"),
    ("compose", "combined"),
    ("compose", "return"),
    ("compose", "always_map"),
    ("compose", "always_combined"),
    ("compose", "always_return"),
)
SEED = 1200462
GRADES = "grades.jsonl.gz"


def open_all(pin, fixed_pin, field_pin):
    meta, h, rows = seal.close(pin)
    extra = s.bind(
        s.R / "score.py",
        *(est.R / x for x in ("result.py", "statistics.py", "metrics.py")),
    )
    predecessors = []
    for study, token in ((est, fixed_pin), (dense, field_pin)):
        record, costs = study.read("recount", token)
        table, more = study.read("result", record["result"])
        assert (table["fixed"], table["field"]) == (meta["fixed"], meta["field"])
        h.update(costs | more)
        predecessors.append(table)
    plain, truth, series, lab, files = access.pin(meta["fixed"], meta["field"], False)
    times = {}
    for u, v in zip(rows, plain, strict=True):
        assert all(u[k] == v[k] for k in ("ordinal", "rgb", "language"))
        assert u["donor"] == v["donor"]
        for name in ("combined", "map"):
            assert all(u["arms"][name][k] == a for k, a in v["arms"][name].items())
        u["coverage"] = v["supporting"]["spelling"]
    for name, doc in zip(("writer", "comparison"), series[:2], strict=True):
        times[name] = dict(
            resource=doc["cost"], times=doc.get("timing", doc.get("times", {}))
        )
    params = access.sizes(series, lab, False)
    params["fallible"] = params["original"] + 1
    params["compose"] = params["original_with_parseq"] + 1
    previous = c.read(s.path("emit"), meta["emission"])
    times["decision"] = dict(
        all_s=previous["counts"]["time_ns"] * 1.0e-9,
        scope="All nine methods, observations and recogniser readings already present",
        resources=previous["cost"],
    )
    return rows, truth, h | extra | files, predecessors[0], params, times


def details(rows, seed):
    if not rows:
        raise ValueError("Missing task")
    contributors = list(dict.fromkeys(x["rgb"] for x in rows))
    totals = stats.summaries(rows, decision.ARMS)
    wrong = [x for x in rows if not x["grade"]["combined"]["strict"]]
    trust = {}
    for name, data in (
        ("all", rows),
        ("wrong", wrong),
        ("correct", [r for r in rows if r["grade"]["combined"]["strict"]]),
    ):
        trust[name] = (
            np.percentile([x["trust"] for x in data], [5, 50, 95]).tolist()
            if data
            else None
        )
    separate = {}
    for k in decision.ARMS:
        a = [r for r in rows if r["arms"][k]["revision"]]
        assert all(r["coverage"] for r in a)
        revised = sum(
            r["arms"][k]["text"] != r["arms"]["combined"]["text"] for r in rows
        )
        separate[k] = dict(
            actions=len(a),
            text_changed=revised,
            original_wrong_placed=sum(x["grade"][k]["hit"] for x in wrong),
            gained_spelling=sum(
                int(r["grade"][k]["strict"] and not r["grade"]["combined"]["strict"])
                for r in rows
            ),
            lost_spelling=sum(
                int(r["grade"]["combined"]["strict"] and not r["grade"][k]["strict"])
                for r in rows
            ),
            crop_changed=sum(
                x["arms"][k]["glyph"] != x["arms"]["combined"]["glyph"] for x in rows
            ),
        )
    changes = Counter()
    for x in rows:
        a = x["grade"]["combined"]["strict"]
        up = int(x["grade"]["return"]["hit"]) - int(x["grade"]["combined"]["hit"])
        changes[
            ("correct" if a else "wrong")
            + "_"
            + ("gain" if up > 0 else "loss" if up < 0 else "tie")
        ] += 1
    return dict(
        n=len(rows),
        photos=len(contributors),
        seed=seed,
        draws=10000,
        totals=totals,
        original_misses=len(wrong),
        legal=sum(x["coverage"] for x in rows),
        trust=trust,
        transitions=dict(changes),
        actions=separate,
        contrasts=stats.contrasts(rows, PAIRS, seed),
    )


def gates(tables):
    def pass_both(tag, metric, bar=0.0):
        return all(
            tables[k]["contrasts"][tag][metric]["low"] > bar for k in ("en", "zh")
        )

    return dict(
        visual=pass_both("return/combined", "hit")
        and pass_both("return/combined", "joint", -0.01),
        adaptive=pass_both("return/constant", "hit"),
        revision=pass_both("compose/combined", "strict")
        and pass_both("compose/combined", "joint"),
    )


def main(pin, first, second):
    t = s.begin("result")
    rows, truth, h, prior, params, times = open_all(pin, first, second)
    for r, y in zip(rows, truth, strict=True):
        r["grade"] = metrics.grade(r, y)
    tables = {}
    for j, k in enumerate(access.LANGUAGES):
        group = [r for r in rows if k == "all" or r["language"] == k]
        report = details(group, SEED + j)
        for ref in ("combined", "map"):
            assert report["totals"][ref] == prior["tables"][k]["totals"][ref]
        print(k, report["n"], report["transitions"], flush=True)
        tables[k] = report
    official = metrics.evaluate(truth, rows, decision.ARMS, where=s.W)
    delta = old.validate(official, tables["all"])
    ledger = c.rows(s.W / GRADES, rows)
    s.publish(
        "result",
        t,
        h,
        seal=pin,
        predecessors=[first, second],
        tables=tables,
        gates=gates(tables),
        official=official,
        maximum=delta,
        parameters=params,
        timing=times,
        grades=ledger,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
