"""Score empty, unique and multiple visual queries against complete occurrence lists."""

from __future__ import annotations
import sys
from time import perf_counter
from collections import defaultdict
import numpy as np

from radial import stream_concordance as net
from research import stream_concordance_sources as src
from research import emit_stream_concordance as emit
from research.stream_exam_kit import save_rows
from research.stream_legend import read, write, sha

VERDICT = src.PUB / "result.json"
GRADES = src.ROOT / "scores.jsonl.gz"
SEED = 841703
DRAWS = 10000
PROGRAM = "research/score_stream_concordance.py"


def mark(wanted, answer):
    pos = [] if answer is None else answer["positions"]
    found = len(set(wanted).intersection(pos))
    assert len(set(pos)) == len(pos)
    return dict(
        available=answer is not None,
        exact=answer is not None and pos == wanted,
        detected=found,
        expected=len(wanted),
        returned=len(pos),
    )


def evaluate(part, pair):
    info, replies = pair
    z, items, queries = info
    targets = src.records(part, z, "keys")
    assert len(targets) == len(queries) == len(replies) // 2
    grades = []
    for q, k in zip(queries, targets, strict=True):
        i = q["id"]
        assert k["id"] == i and q["donor"] == k["other"] and k["page"] == q["page"]
        assert src.KINDS[min(len(k["ordered"]), 2)] == k["relation"]
        matched = [x for x in k["ordered"] if x is not None]
        assert matched == sorted(set(matched))
        both = all(q[m] is not None for m in src.MODES)
        result = {}
        for j, mode in enumerate(src.MODES):
            rec = replies[2 * i + j]
            assert rec["id"] == i and rec["mode"] == mode
            assert set(rec["answers"]) == set(net.MEASURES)
            result[mode] = {a: mark(k["ordered"], out) for a, out in rec["answers"].items()}
            assert all(v["available"] == (q[mode] is not None) for v in result[mode].values())
        grades.append(
            dict(
                part=part,
                id=i,
                page=q["page"],
                work=k["group"],
                relation=k["relation"],
                outside=k["outside"],
                supplementary=k["ext"],
                alias=k["aliases"] > 1,
                earlier=k["earlier"],
                both=both,
                recoverable=None not in k["ordered"],
                missing_detections=len(k["ordered"]) - len(matched),
                grades=result,
            )
        )
    return grades


def combine(rows):
    n = len(rows)
    ok = sum(r["exact"] for r in rows)
    tp = sum(r["detected"] for r in rows)
    y = sum(r["expected"] for r in rows)
    z = sum(r["returned"] for r in rows)

    def div(a, b):
        return a / b if b else None

    return dict(
        n=n,
        exact=ok,
        rate=div(ok, n),
        missing=sum(not r["available"] for r in rows),
        any=sum(r["returned"] > 0 for r in rows),
        expected=y,
        returned=z,
        correct=tp,
        precision=div(tp, z),
        recall=div(tp, y),
        f1=div(2 * tp, y + z),
    )


def panel(grades, mode, arm):
    def get(a):
        return a["grades"][mode][arm]

    groups = {k: combine([get(g) for g in grades if g["relation"] == k]) for k in src.KINDS}
    overall = combine(list(map(get, grades)))
    overall["macro"] = (
        sum(s["rate"] for s in groups.values()) / 3 if all(s["n"] for s in groups.values()) else None
    )
    return dict(
        all=overall, positive=combine([get(o) for o in grades if o["relation"] != "absent"]), **groups
    )


def subsets(rows):
    yield "all", rows
    for k in ["both", "outside", "supplementary", "alias", "earlier", "recoverable"]:
        yield k, [o for o in rows if o[k]]
    bywork = defaultdict(list)
    for o in rows:
        bywork[o["work"]].append(o)
    for j, g in enumerate(bywork.values(), 1):
        yield "work_" + str(j), g


def summarize(rows):
    return {
        k: {mode: {a: panel(items, mode, a) for a in net.MEASURES} for mode in src.MODES}
        for k, items in subsets(rows)
    }


def paired(rows):
    cells = [(m, a) for m in src.MODES for a in net.MEASURES]
    pages = {}
    work = defaultdict(list)
    for g in rows:
        if g["page"] not in pages:
            work[g["work"]].append(len(pages))
            pages[g["page"]] = len(pages)
    # One common multiplicity matrix for all treatments and strata.
    mult = np.zeros((DRAWS, len(pages)))
    rng = np.random.default_rng(SEED)
    for pp in work.values():
        draws = rng.integers(len(pp), size=(DRAWS, len(pp)))
        for col, index in enumerate(pp):
            mult[:, index] = (draws == col).sum(1)
    base = np.zeros((len(pages), 3, 1 + len(cells)))
    for g in rows:
        arr = base[pages[g["page"]], src.KINDS.index(g["relation"])]
        arr[0] += 1
        arr[1:] += [g["grades"][m][a]["exact"] for m, a in cells]
    draw = (mult @ base.reshape(len(pages), -1)).reshape(DRAWS, 3, -1)
    assert (draw[:, :, 0] > 0).all()

    def compare(u, v):
        a, b = cells.index(u) + 1, cells.index(v) + 1
        d = ((draw[:, :, a] - draw[:, :, b]) / draw[:, :, 0]).mean(1)
        mean = float(((base[:, :, a].sum(0) - base[:, :, b].sum(0)) / base[:, :, 0].sum(0)).mean())

        def wins(x, y):
            return sum(
                g["grades"][x[0]][x[1]]["exact"] and not g["grades"][y[0]][y[1]]["exact"] for g in rows
            )

        return dict(
            arms=[list(u), list(v)],
            mean=mean,
            interval=np.quantile(d, [0.025, 0.975]).tolist(),
            gain=wins(u, v),
            loss=wins(v, u),
        )

    return compare


def decide(rows, summary, policy):
    pairs = paired(rows)
    result = {}
    for mode in src.MODES:
        fixed = policy[mode]["fixed"]
        chosen = policy[mode]["learned"]
        vs_locked = pairs((mode, chosen), (mode, fixed))
        side = pairs((mode, "contextual"), (mode, "local"))
        scores = summary["all"][mode][chosen]
        groups = scores["absent"]
        checks = dict(
            improvement=vs_locked["interval"][0] > 0,
            macro=scores["all"]["macro"] >= 0.5,
            false_return=groups["any"] / groups["n"] <= 0.2,
            positive_f1=(scores["positive"]["f1"] or 0) >= 0.5,
        )
        result[mode] = dict(
            selected=chosen,
            locked=vs_locked,
            context_minus_local=side,
            checks=checks,
            eligible=all(checks.values()),
        )
    return result


def main(pin):
    start = perf_counter()
    cg = src.cpu()
    if VERDICT.exists() or GRADES.exists():
        raise ValueError("Measured already")
    _, c, both = emit.released(pin)
    rows = {p: evaluate(p, both[p]) for p in emit.PARTS}
    scores = {p: summarize(rows[p]) for p in emit.PARTS}
    for m, cfg in c["policy"].items():
        for arm, r in cfg["dev"].items():
            assert abs(scores["dev"]["all"][m][arm]["all"]["macro"] - r["utility"] / r["scale"]) < 1e-13
    decision = decide(rows["test"], scores["test"], c["policy"])
    grades = save_rows(GRADES, [r for p in emit.PARTS for r in rows[p]])
    assert sha(emit.FREEZE) == pin and read(emit.CAL) == c
    write(
        VERDICT,
        dict(
            freeze=pin,
            script=sha(PROGRAM),
            grades=grades,
            seed=SEED,
            draws=DRAWS,
            decision=decision,
            scores=scores,
            cost=src.receipt(cg, start),
        ),
    )
    print(decision, sha(VERDICT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
