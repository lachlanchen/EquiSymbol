"""Post-closure document transfer grading. No transcripts enter inference."""

import sys
from collections import Counter
import numpy as np
from research.visual_dialogue import common as c
from research.document_reading import assess, seal
from research.one_field import seal as field
from research.visual_localization import capture as locator
from . import fit, scans, scan_output as outputs, measure


def authenticated(pin):
    joint = fit.load("scans/freeze", pin)
    if set(joint["receipts"]) != set(outputs.ARMS) or set(joint["replay"]) != set(
        outputs.ARMS
    ):
        raise ValueError("Missing writer")
    replies = {}
    for arm, p in joint["receipts"].items():
        assert joint["bindings"][str(fit.E / "scans" / (arm + ".json"))] == p
        meta, _, rows = outputs.read(arm, p)
        assert (
            meta["inputs"] == joint["sources"]
            and len(rows) == joint["replay"][arm]["requests"]
        )
        replies[arm] = {(row["row"], row["view"]): row for row in rows}
    with scans.Scans(joint["sources"]) as cache:
        for j, g in enumerate(scans.r.plan(cache.turns)):
            for q in g:
                address = outputs.prompt_address(cache, q, j)
                for arm in outputs.ARMS:
                    row = replies[arm][q.i, q.key]
                    assert address == {k: row[k] for k in address}
    return joint, cache.meta["originals"], cache.turns, replies


def rate(record, references):
    stopped = record["text"] is not None and record["stop"] in c.STOP
    if stopped != record["valid"]:
        raise ValueError("Changed stop status")
    text = record["text"] if stopped else ""
    return dict(
        **assess.measures(text, references), stopped=stopped, stop=record["stop"]
    )


def ratings(turns, replies, truth):
    for i, row in enumerate(turns):
        refs = truth[row["index"]]
        yield dict(
            index=row["index"],
            clean=row["clean"],
            scores={
                arm: {v: rate(out[i, v]["record"], refs) for v in c.VIEWS}
                for arm, out in replies.items()
            },
        )


def comparison(entries):
    if not entries:
        return None
    stats = {}
    values = {}
    for arm in outputs.ARMS:
        stats[arm] = {}
        for view in c.VIEWS:
            rows = [e["scores"][arm][view] for e in entries]
            for k in ("anls", "exact", "literal"):
                values[arm, view, k] = np.array([r[k] for r in rows], dtype=np.float64)
            stats[arm][view] = dict(
                anls=float(values[arm, view, "anls"].mean()),
                exact=int(values[arm, view, "exact"].sum()),
                literal=int(values[arm, view, "literal"].sum()),
                clean_stops=sum(r["stopped"] for r in rows),
                stops=Counter(r["stop"] for r in rows),
            )
    intervals = {}

    def pair(label, x, y):
        intervals[label] = {
            k: measure.interval(values[x + (k,)] - values[y + (k,)])
            for k in ("anls", "exact", "literal")
        }

    for j, arm in enumerate(outputs.ARMS):
        for prev in outputs.ARMS[:j]:
            for view in c.VIEWS:
                pair(f"{arm}-{prev}/{view}", (arm, view), (prev, view))
        for view in c.VIEWS[1:]:
            pair(f"{arm}/photograph-{view}", (arm, "photograph"), (arm, view))
    return dict(n=len(entries), metrics=stats, paired=intervals)


def score(pin, documents, fields, locations):
    clock = c.start()
    path = fit.fresh("scans/result")
    joint, originals, turns, replies = authenticated(pin)
    field.verified(fields)
    locator.closed(locations)
    if seal.check(documents)["binding"]["roster"] != originals:
        raise ValueError("Validation roster mismatch")
    # The publisher answer column is opened only after the four output seals.
    truth = assess.official(documents)
    rows = list(ratings(turns, replies, truth))
    assert len(rows) == len({x["index"] for x in rows}) == 256
    total = comparison(rows)
    clean = comparison([r for r in rows if r["clean"]])
    decision = {
        k: total["paired"][k]["anls"]["lower"] > 0.0
        for k in ("forecast-small/photograph", "forecast/photograph-replacement")
    }
    decision["passed"] = all(decision.values())
    ledger = c.rows(outputs.ROOT / "ratings.jsonl.gz", rows)
    assert list(c.consume(outputs.ROOT / "ratings.jsonl.gz", ledger)) == rows
    bindings = {
        **joint["bindings"],
        str(fit.E / "scans/freeze.json"): pin,
        str(seal.OUT): documents,
        str(field.OUT): fields,
        str(locator.FREEZE): locations,
        **c.pins(
            [
                fit.R / "scan_score.py",
                fit.R / "measure.py",
                "research/document_reading/assess.py",
                "research/document_reading/credit.py",
                "research/document_reading/seal.py",
                "research/one_field/seal.py",
                "research/visual_localization/capture.py",
            ]
        ),
    }
    c.verify(bindings)
    print(
        decision,
        c.save(
            path,
            dict(
                bindings=bindings,
                freeze=pin,
                ledger=ledger,
                all=total,
                disjoint=clean,
                seed=measure.SEED,
                draws=measure.DRAWS,
                decision=decision,
                cost=c.cost(clock),
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    score(*sys.argv[1:])
