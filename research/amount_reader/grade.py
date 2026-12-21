"""Score fixed five-field outputs. Released summaries contain no case wording."""

from collections import Counter
import itertools
import sys

import numpy as np

from equisymbol.visual_dialogue import amount_lens as m, occupancy
from . import seal, study as s, amounts, emit
from .study import c


N = 10000
METHODS = tuple(itertools.chain.from_iterable(emit.METHODS.values()))
D = list(m.NAMES)
BASES = tuple(method for method in METHODS if method != "joint")
FIELDS = (
    "exact",
    "present_exact",
    "digits",
    "present_digits",
    "absence_hit",
    "absence_output",
    "format_error",
    "incomplete",
    "location",
    "grounded",
    "available",
)


def matches(v):
    return bool(v is not None and (v == "?" or amounts.RUN.fullmatch(v)))


def general_text(record):
    r = record["record"]
    if r["valid"] and r["stop"] in c.STOP and r["text"] is not None:
        return r["text"].strip()
    return None


def answers(method, row):
    if method == "form":
        (value,) = (general_text(r) for r in row["passages"])
        parts = [x.strip() for x in value.splitlines()] if value else []
        if len(parts) != m.D or not all(parts):
            parts = [None] * m.D
    else:
        parts = [general_text(r) for r in row["passages"]]
    return [
        dict(value=v, site=0, status="complete" if v is not None else "incomplete")
        for v in parts
    ]


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union else 0.0


def digits(s):
    return s.replace(",", "").replace(".", "")


def role(f, gold, words, boxes):
    v = f["value"]
    key = gold["target"]
    status = gold["status"]
    present = status != "absent"
    complete = f["status"] != "incomplete"
    valid = complete and matches(v)
    exact = valid and key is not None and v == key
    simplified = valid and key is not None and digits(v) == digits(key)
    attributed = False
    possible = False
    if status == "present" and boxes:
        labelled = [words[i]["box"] for i in gold["ids"] if words[i]["box"]]
        possible = any(iou(a, b) >= 0.5 for a in boxes for b in labelled)
        if f["site"]:
            attributed = any(iou(boxes[f["site"] - 1], b) >= 0.5 for b in labelled)
    return dict(
        exact=exact,
        present_exact=exact and present,
        digits=simplified,
        present_digits=simplified and present,
        absence_hit=exact and not present,
        absence_output=valid and v == "?",
        format_error=not valid,
        incomplete=not complete,
        location=attributed,
        grounded=attributed and exact,
        available=possible,
    )


def scores(labels, method, r):
    compact = method in emit.METHODS["small"]
    results = r["fields"] if compact else answers(method, r)
    boxes = r.get("boxes", [])
    values = [
        role(f, g, labels["candidates"], boxes)
        for f, g in zip(results, labels["values"], strict=True)
    ]
    correct = [i["exact"] for i in values]
    out = dict(
        seconds=r["seconds"],
        decode_s=r["decode_s"],
        all_five=all(correct),
        fields=values,
    )
    if compact:
        chosen = [v["site"] for v in results if v["site"]]
        unconstrained = occupancy.solve(np.asarray(r["scores"])[None], joint=False)[
            0
        ].tolist()
        ordinary = [i for i in unconstrained if i]
        out.update(
            reuse=len(chosen) > len(set(chosen)),
            unrestricted_reuse=len(ordinary) > len(set(ordinary)),
            chosen=len(chosen),
            unique_sites=len(set(chosen)),
        )
    return out


def collect(closure):
    groups, releases, base = seal.closed(closure)
    it = {k: iter(v) for k, v in releases.items()}
    records = {}
    for split in s.FOLDS:
        ledger = []
        for row, ann in zip(groups[split], s.annotations(split), strict=True):
            labels = amounts.label(ann)
            if labels["size"] != row["size"]:
                raise ValueError("Unmatched target geometry")
            original = [f["status"] for f in labels["values"]]
            same = [f["target"] for f in labels["values"] if f["status"] == "present"]
            seen = dict()
            for body in it.values():
                item = next(body)
                assert all(row[k] == item[k] for k in row)
                seen.update(item["arms"])
            grades = {k: scores(labels, k, seen[k]) for k in METHODS}
            ledger.append(
                dict(
                    split=split,
                    ordinal=row["index"],
                    rgb=row["rgb"],
                    statuses=original,
                    duplicate=len(set(same)) < len(same),
                    arms=grades,
                )
            )
        assert len(ledger) == 100
        records[split] = ledger
    assert all(next(v, None) is None for v in it.values())
    return records, base


def draws(rows):
    """Resample distinct photographs in first appearance order."""
    order = list(dict.fromkeys(r["rgb"] for r in rows))
    ids = np.asarray([order.index(r["rgb"]) for r in rows])
    g = len(order)
    rand = np.random.Generator(np.random.PCG64(s.SEED))
    picks = rand.integers(0, g, (N, g))
    counts = np.zeros((N, g), np.int64)
    np.add.at(counts, (np.arange(N)[:, None], picks), 1)
    return counts[:, ids], g


def interval(top, bottom, boot):
    num = boot @ top
    den = boot @ bottom
    ok = den > 0
    if not (bottom.sum() > 0 and ok.any()):
        raise ValueError("Undefined contrast")
    estimate = float(top.sum() / bottom.sum())
    lo, hi = np.quantile(num[ok] / den[ok], [0.025, 0.975])
    return dict(value=estimate, lo=float(lo), hi=float(hi), samples=int(ok.sum()))


def tabulate(rows, method):
    data = [r["arms"][method] for r in rows]
    matrices = {
        k: np.asarray([[f[k] for f in q["fields"]] for q in data], dtype=np.int64)
        for k in FIELDS
    }
    all_five = np.asarray([q["all_five"] for q in data], dtype=np.int64)
    wall = np.array([q["seconds"] for q in data])
    decode = np.array([q["decode_s"] for q in data])
    assert (decode > 0).all() and (wall > decode).all()
    return dict(
        **matrices, all_five=all_five, wall=wall, decode=decode, remaining=wall - decode
    )


def summary(rows, method, data, present):
    values = {k: int(data[k].sum()) for k in FIELDS}
    correct_absence = values["absence_hit"]
    guessed = values["absence_output"]
    values.update(
        precision_absence=correct_absence / guessed if guessed else None,
        recall_absence=correct_absence / int((1 - present).sum())
        if (1 - present).sum()
        else None,
        all_five=int(data["all_five"].sum()),
        per_role={k: data[k].sum(0).tolist() for k in FIELDS},
        seconds={
            k: dict(
                total=float(data[k].sum()),
                median=float(np.median(data[k])),
                p95=float(np.quantile(data[k], 0.95)),
            )
            for k in ("wall", "decode", "remaining")
        },
    )
    if method in emit.METHODS["small"]:
        for k in ("reuse", "unrestricted_reuse", "chosen", "unique_sites"):
            values[k] = sum(r["arms"][method][k] for r in rows)
    else:
        for k in ("grounded", "location", "available"):
            del values[k], values["per_role"][k]
    return values


def contrast(main, other, present, boot, places):
    one = np.ones(len(present), np.int64)
    den = present.sum(1)
    out = {}
    for name in (
        "exact",
        "present_exact",
        "digits",
        "present_digits",
        *(("location", "grounded") if places else ()),
    ):
        a, b = main[name], other[name]
        counts = one * m.D if name in ("exact", "digits") else den
        out[name] = interval((a - b).sum(1), counts, boot) | dict(
            gains=int((a > b).sum()), losses=int((b > a).sum()), n=int(counts.sum())
        )
    out["all_five"] = interval(main["all_five"] - other["all_five"], one, boot)
    out["time_ratio"] = interval(other["wall"], main["wall"], boot)
    return out


def report(rows):
    boot, n = draws(rows)
    present = np.array([[v != "absent" for v in r["statuses"]] for r in rows], np.int64)
    data = {k: tabulate(rows, k) for k in METHODS}
    panels = {k: summary(rows, k, data[k], present) for k in METHODS}
    differences = {
        k: contrast(data["joint"], data[k], present, boot, k in emit.METHODS["small"])
        for k in BASES
    }
    statuses = Counter(v for r in rows for v in r["statuses"])
    # The duplicate-amount stratum measures the location problem directly.
    repeated = np.asarray([r["duplicate"] for r in rows], dtype=bool)
    multiple = {
        k: {
            j: int(data[k][j][repeated].sum())
            for j in (
                "exact",
                "all_five",
                *(("grounded", "location") if k in emit.METHODS["small"] else ()),
            )
        }
        for k in METHODS
    }
    return dict(
        photographs=len(rows),
        distinct=n,
        fields=len(rows) * m.D,
        status=statuses,
        roles=D,
        present=int(present.sum()),
        present_by_role=present.sum(0).tolist(),
        duplicate_photos=int(repeated.sum()),
        on_duplicates=multiple,
        methods=panels,
        joint_minus=differences,
    )


def decisions(splits):
    def requires(names, keys, threshold):
        return all(
            x["joint_minus"][n][k]["lo"] > threshold
            for x in splits.values()
            for n in names
            for k in keys
        )

    combined = requires(["independent"], ["exact"], 0.0)
    training = requires(["constrained"], ["exact"], 0.0)
    same = requires(emit.METHODS["general"], ["exact", "present_exact"], -0.02)
    speed = requires(emit.METHODS["general"], ["time_ratio"], 100.0)
    return dict(
        joint_improvement=combined,
        attributed_to_training=combined and training,
        parity=same,
        timing_above_100=speed,
        matched_hundredfold=same and speed,
    )


def main(closure):
    start, b = s.begin("grade")
    data, inputs = collect(closure)
    splits = {k: report(x) for k, x in data.items()}
    rule = decisions(splits)
    private = s.W / "grades.jsonl.gz"
    store = c.rows(private, (x for group in data.values() for x in group))
    s.finish(
        "grade",
        start,
        b | inputs,
        seed=s.SEED,
        bootstrap=N,
        closure=closure,
        ledger=store,
        splits=splits,
        decision=rule,
    )
    print(rule, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
