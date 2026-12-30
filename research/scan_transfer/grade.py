"""Compare frozen Page reports with application replies on the identical inputs."""

import os
import sys
from collections import Counter
import numpy as np

from research.observed_pages import result as original
from research.page_memory import grade as prior
from . import emit as e, seal
from .emit import c, s, cap

OUT = e.A / "result.json"
MEASURES = ("exact", "similarity")


def stored(pin):
    r = c.read(seal.OUT, pin)
    assert r["complete"] and r["code"] == c.sha(seal.__file__)
    receipt = c.read(e.OUT, r["source"])
    assert receipt["complete"] and receipt["bindings"] == e.binding(
        receipt["bindings"]["release"]
    )
    rows = list(c.consume(seal.ANSWERS, r["rows"]))
    cases, _ = e.addresses()
    assert len(rows) == 320 and sum(y["marks"] for y in rows) == r["reply_marks"]
    for i, (item, req) in enumerate(zip(rows, e.request(cases), strict=True)):
        assert all(item[k] == v for k, v in req.items()) and item["ordinal"] == i
    return rows, cases


def other(pin, cases):
    r = c.read(s.path("result"), pin)
    assert r["stage"] == "result" and r["seed"] == s.SEED
    assert c.read(s.path("client"), r["client"])["reservation"] == e.RESERVE
    index = {}
    for x, req in zip(
        c.consume(s.A / "observations.jsonl.gz", r["observations"]),
        s.plan(cases),
        strict=True,
    ):
        assert (
            x["index"] == req["index"]
            and x["side"] == req["side"]
            and x["arm"] == req["mode"]
            and x["serial"] == req["serial"]
        )
        index[x["index"], x["side"], x["arm"]] = [x[k] for k in MEASURES]
    assert len(index) == 160 * 12
    return index


def compare(rows, cases, previous, refs):
    by = {(v["index"], v["side"]): v for v in rows}
    assert len(by) == 320
    credits = {
        (i, side): original.grade(row, refs[row["id"]]) for (i, side), row in by.items()
    }
    per = []
    groups = {
        kind: [r["index"] for r in cases if r["dataset"] == kind]
        for kind, _, _ in s.KINDS
    }
    for row in rows:
        grant = credits[row["index"], row["side"]]
        per.append(
            dict(
                index=row["index"],
                ordinal=row["ordinal"],
                side=row["side"],
                exact=grant[0],
                similarity=grant[1],
            )
        )
    result = {}
    for group in [*groups, "english"]:
        strata = (
            [groups[k] for k, lang, _ in s.KINDS if lang == "en"]
            if group == "english"
            else [groups[group]]
        )
        ids = [i for x in strata for i in x]
        seq = {i: j for j, i in enumerate(ids)}
        # Preserve the earlier circular donor dependence within each collection.
        draws = original.draws([[seq[i] for i in x] for x in strata])
        plain, swap = (np.array([credits[i, side] for i in ids]) for side in s.PICTURES)
        compare = {
            "displaced": swap,
            **{
                m: np.asarray([previous[i, "original", m] for i in ids])
                for m in s.METHODS
            },
        }
        changes = {}
        for method, table in compare.items():
            x = plain - table
            changes[method] = dict(
                exact=int(table[:, 0].sum()),
                similarity=float(table[:, 1].mean()),
                gains=int((x[:, 0] > 0).sum()),
                losses=int((x[:, 0] < 0).sum()),
                delta=dict(zip(MEASURES, original.interval(x, draws), strict=True)),
            )
        result[group] = dict(n=len(ids), differences=changes)
        for side, values in zip(s.PICTURES, [plain, swap], strict=True):
            block = [by[i, side] for i in ids]
            result[group][side] = dict(
                exact=int(values[:, 0].sum()),
                similarity=float(values[:, 1].mean()),
                stops=dict(Counter(r["stop"] for r in block)),
                cameras=dict(Counter(r["camera"] for r in block)),
                spelled=sum(bool(r["answer"]) for r in block),
                marks=sum(r["marks"] for r in block),
                missing_spelling=sum(bool(r["unresolved"]) for r in block),
                seconds=sum(r["seconds"] for r in block),
                median_seconds=float(np.median([r["seconds"] for r in block])),
            )
    return result, per


def main(frozen, op, page):
    os.umask(0o077)
    cg, t = cap.setup((OUT,), cpu=True)
    rows, cases = stored(frozen)
    previous = other(op, cases)
    pm = c.read(prior.OUT, page)
    raw = c.read(e.OUT, c.read(seal.OUT, frozen)["source"])
    assert (
        pm["complete"]
        and c.read(prior.seal.OUT, pm["bindings"]["freeze"])["bindings"]["model"]
        == raw["bindings"]["release"]
    )
    summary, per = compare(rows, cases, previous, original.references(cases))
    h = c.rows(e.A / "observations.jsonl.gz", per)
    assert list(c.consume(e.A / "observations.jsonl.gz", h)) == per
    decision = {
        name: summary["english"]["differences"][name]["delta"]["exact"]["low"] > 0
        for name in ("extract", "displaced")
    }
    decision.update(
        transfer=pm["decision"]["transfer"],
        communication=pm["decision"]["page_communication"],
    )
    cost = cap.cpu_cost(cg, t)
    assert cost["seconds"] < 2700
    print(
        "transfer",
        decision,
        c.save(
            OUT,
            dict(
                sources=dict(
                    verified=frozen,
                    service=op,
                    page=page,
                    scoring=c.sha(original.__file__),
                    code=c.sha(__file__),
                ),
                summary=summary,
                observations=h,
                seed=s.SEED,
                criteria=decision,
                clears_score_criteria=all(decision.values()),
                cost=cost,
                complete=True,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
