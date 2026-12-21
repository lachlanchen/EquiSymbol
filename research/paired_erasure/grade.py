"""Estimate matched question-by-window effects after all four releases close."""

from __future__ import annotations

from collections import Counter
from itertools import islice
import sys

import numpy as np

from research.written_evidence import score
from research.paper_view import grade as original
from . import study as s


PRIMARY = ("visible", "correct")
OTHER = (
    "packet",
    "marks",
    "feedback",
    "decisions",
    "full",
    "complete",
    "cap",
    "invalid",
    "early",
    "late",
)
SEED = 1200405


def trials(prev, changed, target):
    r = prev["record"]
    t = changed["record"]
    natural = t["valid"] and t["stop"] in s.c.STOP
    both = natural and r["valid"] and r["stop"] in s.c.STOP
    return dict(
        visible=both and r["visible"] == t["visible"],
        correct=score.exact(changed, target, s.paper.pair.clean),
        packet=both and changed["packet"] == prev["packet"],
        marks=both and changed["marks"] == prev["marks"],
        feedback=both and r["feedback"] == t["feedback"],
        decisions=both
        and r["boundaries"] == t["boundaries"]
        and r["feedback"] == t["feedback"],
        full=both
        and r == t
        and prev["packet"] == changed["packet"]
        and prev["marks"] == changed["marks"],
        complete=natural,
        cap=t["stop"] == "cap",
        invalid=t["stop"] != "cap" and not natural,
        early=natural and len(t["feedback"]) < len(r["feedback"]),
        late=natural and len(t["feedback"]) > len(r["feedback"]),
    )


def cross(initial, row, targets):
    if [q["id"] for q in initial] != list(s.KEYS):
        raise ValueError("Question order")
    results = {}
    for j, name in enumerate(s.ARMS):
        cols = row["views"][2 * j : 2 * j + 2]
        if [(v["arm"], v["owner"]) for v in cols] != [(name, q) for q in s.KEYS]:
            raise ValueError("Mask order")
        values = []
        for k, question in enumerate(s.KEYS):
            for col in cols:
                raw = row["calls"][col["indices"][k]]
                if raw["question"] != question or raw["visual"] != col["visual"]:
                    raise ValueError("Inconsistent intervention")
                values.append(trials(initial[k], raw, targets.get(question)))
        results[name] = {
            key: "".join(str(int(d[key])) for d in values) for key in PRIMARY + OTHER
        }
        if cols[0]["visual"] == cols[1]["visual"] and any(
            v[::2] != v[1::2] for v in results[name].values()
        ):
            raise ArithmeticError("Equal views must give equal answers")
    return results


def summarize(arr):
    pos = arr[:, [1, 2]] - arr[:, [0, 3]]
    totals = pos.sum(axis=1)
    return dict(
        counts=arr.sum(0).reshape(2, 2).tolist(),
        pattern=Counter("".join(map(str, row)) for row in arr),
        directions=[
            dict(
                specific=int((v > 0).sum()),
                reverse=int((v < 0).sum()),
                tied=int((v == 0).sum()),
            )
            for v in pos.T
        ],
        both_positive=int((totals == 2).sum()),
        both_negative=int((totals == -2).sum()),
        value=float(totals.mean() / 2),
    ), totals


def interval(delta, draw):
    a = np.asarray(delta, dtype=np.int16)
    return dict(
        value=float(a.mean() / 2),
        ci=np.quantile(a[draw].sum(axis=1) / (2 * len(a)), [0.025, 0.975]).tolist(),
    )


def matrix(rows):
    # One pattern per original receipt in the public histogram, no item order.
    keys = PRIMARY + OTHER
    public = [tuple(r[arm][key] for key in PRIMARY for arm in s.ARMS) for r in rows]
    order = sorted(range(len(rows)), key=public.__getitem__)
    hist = Counter(" ".join(v) for v in public)
    out = {"pages": len(rows), "crossed": hist}
    if not rows:
        return out
    draw = np.random.Generator(np.random.PCG64(SEED)).integers(
        len(rows), size=(10000, len(rows))
    )
    for key in keys:
        arms = {}
        effects = []
        for arm in s.ARMS:
            arr = np.array(
                [[int(d) for d in rows[i][arm][key]] for i in order], dtype=np.int16
            )
            if arr.shape != (len(rows), 4) or arr.min() < 0 or arr.max() > 1:
                raise ValueError("Binary paired outcomes required")
            summary, values = summarize(arr)
            if key in PRIMARY:
                summary.update(interval(values, draw))
            arms[arm] = summary
            effects.append(values)
        if key in PRIMARY:
            arms["difference"] = interval(effects[0] - effects[1], draw)
        out[key] = arms
    return out


def decision(report):
    def ok(name):
        return all(report[k][name]["ci"][0] > 0 for k in PRIMARY)

    return dict(specific=ok("across"), added=ok("across") and ok("difference"))


def join(freeze, paired_pin, obs_result):
    released = s.receipt("freeze", freeze)
    req = s.receipt("read", released["read"])
    keys = ("observer", "release", "original")
    prior = s.observer.receipt("result", obs_result)
    if (
        not released["passed"]
        or released["counts"]["logical"] != 2864
        or released["counts"]["pages"] != 358
        or prior["paired"] != paired_pin
        or prior["freeze"] != released["observer"]
        or any(req[k] != released[k] for k in keys)
    ):
        raise ValueError("Incomplete or mismatched releases")
    _, obs, _ = s.bind(*(req[k] for k in ("observer", "original", "release")))
    _, roster = original.bind(req["original"], paired_pin)
    raw = list(s.rows(req))
    initial = list(s.close.every(obs))
    old = list(
        s.c.consume(s.observer.W / "scans-score.jsonl.gz", prior["rows"]["scans"])
    )
    if (len(raw), len(initial), len(old)) != (358, 716, 358):
        raise ValueError("Incomplete joint release")
    # First eligible label read. Use exactly the same answer and membership tests.
    truth = original.annotations()
    pairs = iter(initial)
    rows = []
    for i, (meta, x, check) in enumerate(zip(roster, raw, old, strict=True)):
        source = truth[meta["ordinal"]]
        pair = list(islice(pairs, 2))
        labels = source.get("entities") or {}
        if (
            score.scan_key(source) != meta["key"]
            or check["key"] != s.c.digest(meta["key"])
            or x["i"] != i
            or x["source"] != meta["blob"]
            or any(t["key"] != meta["key"] or x["visual"] != t["visual"] for t in pair)
            or check["exact"] != score.receipt_text(pair, source)[0]
        ):
            raise ValueError("Changed receipt")
        rows.append(
            dict(
                i=i,
                eligible=check["clean"],
                initial=check["exact"],
                stopped=[r["record"]["valid"] for r in pair],
                data=cross(pair, x, labels),
            )
        )
    if sum(item["eligible"] for item in rows) != prior["scans"]["eligible"]:
        raise ValueError("Eligibility drift")
    return rows


def run(freeze, paired_pin, obs_result):
    tick = s.start("result")
    pins = s.c.pins(
        [
            *s.sources(),
            s.ROOT / "grade.py",
            s.ROOT / "verify.py",
            s.E / "freeze.json",
            s.E / "read.json",
            s.observer.E / "result.json",
            s.observer.R / "score.py",
            s.paper.R / "grade.py",
            s.paper.pair.E / "freeze.json",
            s.paper.pair.R / "study.py",
            s.paper.pair.R / "closure.py",
        ]
    )
    rows = join(freeze, paired_pin, obs_result)
    full = matrix([r["data"] for r in rows])
    clean = matrix([r["data"] for r in rows if r["eligible"]])
    initial = {
        k: np.array([r[k] for r in rows]).sum(0).tolist()
        for k in ("initial", "stopped")
    }
    verdict = decision(full)
    s.save(
        "result",
        tick,
        pins,
        freeze=freeze,
        paired=paired_pin,
        baseline=obs_result,
        seed=SEED,
        draws=10000,
        ordering=[
            "visible across",
            "visible address",
            "correct across",
            "correct address",
        ],
        cells="Rows are questions, columns are erased regions, date then total in both. Row major.",
        initial=initial,
        full=full,
        clean=clean,
        decision=verdict,
        rows=s.c.rows(s.W / "scores.jsonl.gz", rows),
    )
    print(verdict, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
