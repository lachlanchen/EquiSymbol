"""Second count from the downloaded rosters, original image coordinates and raw answers.

Neither the scoring code nor its per-request decisions are imported here. The summaries
are read for agreement only after re-deriving the decisions for all photographed cells.
"""

from collections import Counter, defaultdict
from itertools import groupby
from operator import itemgetter
from unicodedata import normalize
import sys

import numpy as np

from . import study as s
from .study import c


def compact(v):
    return "".join(normalize("NFKC", v).split())


def number(v):
    return "".join(filter(str.isdecimal, compact(v)))


def expected():
    panel = s.read("panel", c.sha(s.path("panel")))
    snapshots = s.read("capture", panel["capture"])
    pages = {
        v["index"]: v
        for v in c.read(s.W / "reserve.json", snapshots["files"]["reserve.json"])
    }
    info = {}
    for q in s.lines("reserve-jobs.jsonl.gz", panel):
        sc = pages[q["index"]]
        row = q["row"]
        entry = None if row is None else sc["rows"][row]
        field = q["role"] if entry else "foil"
        info["h-" + q["id"]] = dict(
            category="hall_" + sc["lang"],
            screen=sc["sha"],
            source=q["district"],
            row=row,
            field=field,
            pair=bool(
                entry
                and number(entry["office"]["text"]) != number(entry["local"]["text"])
            ),
            response=entry[field]["text"] if entry else None,
            bounds=entry[field]["box"] if entry else None,
        )
    render = s.read("screens", c.sha(s.path("screens")))
    retained = s.read("selection", render["selection"])
    cells = {x["id"]: x for x in s.lines("wiki-pictures.jsonl.gz", render)}
    for rec in s.lines("wiki-dev.jsonl.gz", retained):
        i, _, j = rec["at"]
        doc = cells[rec["id"]]
        info["w-" + str(rec["example"])] = dict(
            category="wiki",
            row=i - 1,
            screen=doc["sha"],
            source=rec["example"],
            field="value",
            pair=False,
            response=rec["grid"][i][j],
            bounds=doc["boxes"][i][j],
        )
    assert len(info) == 352
    return info


def inside(rect, cuts, surface, span):
    left, top, right, bottom = rect
    lo, hi = span
    assert len(surface) == len(cuts)
    ink = [
        c
        for sym, c in zip(surface[lo:hi], cuts[lo:hi], strict=True)
        if not sym.isspace()
    ]
    return int(
        bool(ink)
        and all(
            2 * left - 8 <= r[0] + r[2] <= 2 * right + 8
            and 2 * top - 8 <= r[1] + r[3] <= 2 * bottom + 8
            for r in ink
        )
    )


def derive(k, known, item):
    assert known["screen"] == item["screen"] and k == item["id"]
    body = item["text"]
    value = body.get("answer", "")
    trace = item.get("trace", {})
    result = Counter(requests=1)
    positive = known["response"] is not None
    if "error" in item:
        result.update(error=1)
        return result
    if not value:
        result["refused"] = int(not positive and trace["status"] == "declined")
        return result
    done = (
        trace["status"] not in {"empty", "declined", "limit"}
        and trace.get("writing", {}).get("stop") != "limit"
    )
    result["complete"] = int(done)
    if positive and done:
        ref = known["response"]
        exact = compact(ref) == compact(value)
        result.update(literal=int(value == ref), normalized=int(exact))
        if known["field"] in ["office", "local"] and number(ref):
            exact = number(ref) == number(value)
        cell = inside(
            known["bounds"], trace["picture"]["cuts"], body["input"], trace["bounds"]
        )
        result.update(
            correct=int(exact),
            right_cell=cell,
            located=cell * exact,
            strict=cell * int(result["normalized"]),
        )
    return result


def summarize(byrole):
    assert set(byrole) == {"address", "office", "local"}
    a = byrole["address"]["located"] and byrole["local"]["located"]
    b = byrole["address"]["strict"] and byrole["local"]["strict"]
    return dict(both=a, strict=b, whole=a * byrole["office"]["located"])


def intervals(rows):
    # Compute the resamples by multiplying district multiplicities by their totals.
    g = sorted(rows, key=itemgetter(0))
    changes = [[pair for _, pair in vs] for _, vs in groupby(g, key=itemgetter(0))]
    counts = np.array([len(v) for v in changes])
    delta = np.array([sum(v) for v in changes])
    n = len(delta)
    assert n == 15
    ix = np.random.default_rng(20270103).integers(n, size=(10000, n))
    frequencies = np.eye(n, dtype=np.int32)[ix].sum(axis=1)
    noise = (frequencies @ delta) / (frequencies @ counts)
    return dict(
        n=len(rows),
        gains=sum(v == 1 for _, v in rows),
        losses=sum(v == -1 for _, v in rows),
        interval=np.quantile(noise, [0.025, 0.975]).tolist(),
        delta=delta.sum() / counts.sum(),
    )


def run(inputs, files):
    observations = defaultdict(Counter)
    index = defaultdict(dict)
    for arm, receipt in files.items():
        for msg in s.lines(arm + ".jsonl.gz", receipt):
            if msg["view"] not in ("picture", "uncorrected"):
                continue
            k = msg["id"]
            target = inputs[k]
            entry = derive(k, target, msg)
            name = target["category"]
            model = arm + "_" + msg["view"]
            observations[name, model] += entry
            if name != "wiki" and target["field"] != "foil":
                key = (name, target["source"], target["row"], model)
                assert target["field"] not in index[key]
                index[key][target["field"]] = entry
    units = {k: summarize(v) for k, v in index.items()}
    return observations, units


def main(pin):
    t, b, prior = s.begin(
        "recount",
        [
            s.R / "recount.py",
            *[
                s.path(k)
                for k in (
                    "screens",
                    "selection",
                    "panel",
                    "capture",
                    "table",
                    "page",
                    "quick",
                    "freeze",
                    "grade",
                )
            ],
        ],
        "labels",
        pin,
    )
    trace = s.read("freeze", c.sha(s.path("freeze")))
    files = {a: s.read(a, p) for a, p in trace["modes"].items()}
    sums, units = run(expected(), files)
    assert sum(q["requests"] for q in sums.values()) == 1408
    book = s.read("grade", prior["grade"])
    assert book["freeze"] == c.sha(s.path("freeze"))
    cases = {}
    limits = {}
    for (name, arm), count in sorted(sums.items()):
        old = book["counts"][name][arm]
        for k in (
            "requests",
            "literal",
            "normalized",
            "correct",
            "right_cell",
            "located",
            "refused",
            "complete",
            "error",
        ):
            assert count[k] == old["summary"][k], (name, arm, k)
        total = dict(count)
        if name != "wiki":
            rows = {
                (unit, j): out
                for (lang, unit, j, m), out in units.items()
                if lang == name and m == arm
            }
            total.update(
                joint=sum(r["both"] for r in rows.values()),
                strict_joint=sum(r["strict"] for r in rows.values()),
                all_three=sum(r["whole"] for r in rows.values()),
            )
            assert (
                len(rows) == old["rows"]["n"]
                and total["joint"] == old["rows"]["both"]
                and total["all_three"] == old["rows"]["all"]
            )
            if arm != "table_picture":
                check = intervals(
                    [
                        (
                            unit,
                            units[name, unit, j, "table_picture"]["both"] - q["both"],
                        )
                        for (unit, j), q in rows.items()
                    ]
                )
                other = book["contrasts"][name][arm]
                assert (
                    check["interval"] == other["interval"]
                    and check["delta"] == other["delta"]
                )
                assert (
                    check["gains"] == other["gains"]
                    and check["losses"] == other["losses"]
                )
                limits.setdefault(name, {})[arm] = check
        cases.setdefault(name, {})[arm] = total
    s.finish(
        "recount",
        t,
        b,
        {},
        prior=pin,
        grade=prior["grade"],
        counts=cases,
        contrasts=limits,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
