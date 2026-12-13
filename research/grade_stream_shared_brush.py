"""Score only the fixed endpoint. Use the earlier independently verified comparison cohort."""

from collections import Counter
import sys
import time
import numpy as np
from research import grade_stream_writing as baseline
from research import recount_stream_writing as audit
from research.emit_stream_shared_brush import sealed, PUB, ROOT
from research.select_stream_shared_brush import OPTION
from research.stream_legend import sha, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

CONTROLS = ("faces", "dense", "refit")
EXPORT = PUB / "result.json"
RAW = ROOT / "judgments.jsonl.gz"


def report(rows):
    a = Counter()
    for r in rows:
        a.update(r["shared"])
    return dict(n=len(rows), **a, precision=a["correct"] / a["accepted"] if a["accepted"] else None)


def changes(rows, col):
    return np.array(
        [
            int(r["shared"]["hit"])
            - int(r["values"][col]["hit"] if col != "exchange" else r["shared"]["exchange"])
            for r in rows
        ],
        dtype="i4",
    )


def contrast(rows):
    v = {}
    columns = []
    for name in CONTROLS + ("exchange",):
        d = changes(rows, name)
        columns.append(d)
        v[name] = dict(wins=int((d == 1).sum()), losses=int((d == -1).sum()), delta=float(d.mean()))
    return v, np.stack(columns, 1)


def group(raw, name):
    filtered = [r for r in raw if r["clean"]]
    rows, d = contrast(filtered)
    diffs = []
    for axis in ["label"] if name == "history" else ["writer", "label"]:
        ci = baseline.intervals(filtered, d, axis)
        reproduction = audit.intervals([r[axis] for r in filtered], d)
        diffs.append(float(abs(ci - reproduction).max()))
        assert diffs[-1] < 1e-12
        for k, limits in zip(rows.values(), ci, strict=True):
            k[axis] = limits.tolist()
    by_id = []
    if name == "stust":
        keys = sorted({r["writer"] for r in filtered})
        assert len(keys) == 6
        for i, key in enumerate(keys):
            subset = [r for r in filtered if r["writer"] == key]
            by_id.append(dict(cluster=i + 1, reading=report(subset), contrasts=contrast(subset)[0]))
    return dict(
        all=report(raw),
        clean=report(filtered),
        contrasts=rows,
        by_id=by_id,
        bootstrap_max_abs=max(diffs),
    )


def retained(result):
    a = result["stust"]["contrasts"]
    return all(a[m][axis][0] > -0.015 for m in ("faces", "dense") for axis in ("writer", "label"))


def run(pin, check):
    start = time.perf_counter()
    root = cpu()
    assert not EXPORT.exists() and not RAW.exists()
    seal, items, preds = sealed(pin)
    recorded = audit.keyed(audit.CHECK, check)
    earlier = audit.keyed(baseline.RESULT, recorded["result"])
    assert (
        recorded["checker"] == sha("research/recount_stream_writing.py")
        and recorded["total"] == 7 * audit.N
    )
    assert earlier["freeze"] == recorded["freeze"] and earlier["selection"] == "faces"
    assert earlier["seed"] == baseline.SEED and earlier["draws"] == baseline.DRAWS
    assert earlier["program"] == sha("research/grade_stream_writing.py")
    orig = list(load_rows(baseline.ARCHIVE, earlier["ledger"]))
    # Check a second way using original Unicode and source hashes, without inferring empty
    # predictions as class -1. Equally exclude original/exchanged empty inputs.
    vocab = audit.originals()[0]
    truth = []
    donors = []
    export = []
    for i, (r, source, p, gold) in enumerate(zip(orig, items, preds, audit.sources(), strict=True)):
        assert r["i"] == source["i"] == p["i"] == i
        assert r["source"] == source["source"] == gold[1] and r["corpus"] == source["corpus"] == gold[0]
        assert r["code"] == vocab.get(gold[2], -1) and r["writer"] == gold[3]
        assert r["donor"] == source["exchange"] and r["label"] == gold[2]
        assert r["clean"] == (gold[4] == "retain" and not r["old"] and not r["drawings"])
        target = r["code"]
        comparison = baseline.matches(preds[r["donor"]], target)
        r["shared"] = baseline.matches(p, target) | {"exchange": comparison["hit"]}
        truth.append(target)
        donors.append(r["donor"])
        export.append(dict(i=i, source=gold[1], **r["shared"]))
    assert len(export) == audit.N
    target = np.asarray(truth)
    top = np.array([p["top"] or [-2] * 5 for p in preds])
    hits = top[:, 0] == target
    take = np.array([p["accepted"] for p in preds])
    for key, vector in dict(
        hit=hits,
        top5=np.any(top == target[:, None], axis=1),
        accepted=take,
        correct=take & hits,
        exchange=top[donors, 0] == target,
    ).items():
        assert np.array_equal(vector, [c[key] for c in export])
    metrics = {}
    for name in audit.D:
        metrics[name] = group([r for r in orig if r["corpus"] == name], name)
        for subset in ("all", "clean"):
            assert metrics[name][subset]["n"] == earlier["sets"][name][subset]["n"]
        n = metrics[name]["clean"]["hit"]
        for arm, m in metrics[name]["contrasts"].items():
            base = (
                metrics[name]["clean"]["exchange"]
                if arm == "exchange"
                else earlier["sets"][name]["clean"]["models"][arm]["hit"]
            )
            assert n - base == m["wins"] - m["losses"]
        print(name, n, metrics[name]["clean"]["n"], flush=True)
    cal = audit.keyed(OPTION, seal["pins"]["option"])
    write(
        EXPORT,
        dict(
            freeze=pin,
            previous=check,
            program=sha(__file__),
            draws=baseline.DRAWS,
            seed=baseline.SEED,
            sets=metrics,
            rows=len(export),
            file=save_rows(RAW, export),
            calibration=cal["outcome"],
            retained=retained(metrics),
            cost=receipt(root, start),
        ),
    )
    print("sealed", sha(EXPORT), retained(metrics), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
