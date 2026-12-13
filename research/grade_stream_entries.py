"""Measure an identically addressed explanation rectangle and separately test refusal."""

from __future__ import annotations
from collections import Counter
from contextlib import ExitStack
import gzip
import itertools
import json
import sys
import time
from pathlib import Path
import fitz
import numpy as np

from radial.stream_dictionary import DECISION
from radial.stream_entry_pixels import FORMS
from research.stream_entry_inventory import PUBLIC, source, BOOKS, original, fingerprint
from research.reserve_stream_entries import SUBSET, RESERVE
from research.questions_stream_entry import INBOX
from research.emit_stream_entries import record, results, load_request
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

RESULT = PUBLIC / "result.json"
KEYS = (
    "pixels",
    "free/shape",
    "free/letters",
    "free/both",
    "balanced/shape",
    "balanced/letters",
    "balanced/both",
)
LIMIT = 2.0
SEED = 20261213


def aligned(proposal, left):
    x, y, r, b = proposal["word"]
    px = (x + r) / 2
    py = (y + b) / 2
    return left[0] - 0.03 <= px <= left[2] + 0.03 and left[1] - 0.005 <= py <= left[3] + 0.005


def intersect(a, b):
    return max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def iou(a, b):
    u = area(intersect(a, b))
    return u / (area(a) + area(b) - u)


def integral(m):
    t = np.zeros((m.shape[0] + 1, m.shape[1] + 1), np.int32)
    t[1:, 1:] = np.cumsum(np.cumsum(m, dtype=np.int32, axis=0), axis=1, dtype=np.int32)
    return t


def amount(t, box):
    x, y, r, b = box
    if not area(box):
        return 0
    return int(t[b, r]) - int(t[b, x]) - int(t[y, r]) + int(t[y, x])


def quality(reference, k, predictions, img):
    true = reference["rows"][k]
    boxes = [
        tuple(int(j * s) for j, s in zip(t["right"], img.size * 2, strict=True))
        for t in reference["rows"]
    ]
    target = boxes[k]
    all_options = []
    for v in predictions:
        prop = v["proposal"]
        candidate = v["box"]
        row = aligned(prop, true["left"])
        ratio = iou(candidate, target)
        strict = bool(row and ratio >= 0.5 and ratio >= max(iou(candidate, b) for b in boxes))
        all_options.append(
            dict(row=int(row), iou=ratio, strict=int(strict), tight=int(strict and ratio >= 0.70))
        )
    return all_options


def key_read(split, pin):
    path = record(split)
    assert sha(path) == pin
    frozen = read(path)
    assert frozen["part"] == split and frozen["predictor"] == sha("research/emit_stream_entries.py")
    pages, fields, source_data = load_request(split, frozen["challenge"], frozen["fits"])
    assert len(fields) == frozen["requests"]
    if split == "test":
        assert sha(DECISION) == frozen["decision"] and read(DECISION)["grade_code"] == sha(
            Path(__file__)
        )
    for f, h in frozen["files"].items():
        assert sha(results(split) / f) == h
    responses = read(results(split) / "scores.json")
    full = SUBSET / (split + ".json")
    assert sha(full) == read(RESERVE)["ledgers"][split]
    raw = INBOX / split / "key.json"
    assert sha(raw) == source_data[split]["files"]["key.json"]
    keys = read(raw)
    assert len(keys) == len(fields)
    return frozen, list(zip(read(full), pages, responses, strict=True)), keys


def observations(split, pin):
    frozen, blocks, keys = key_read(split, pin)
    rows = []
    with ExitStack() as stack:
        books = {b: stack.enter_context(fitz.open(source(b))) for b in BOOKS}
        for number, (target, page, res) in enumerate(blocks):
            assert page["pixels"] == target["pixels"] == res["pixels"] and page["ids"] == res["ids"]
            assert set(res["best"]) == set(KEYS) == set(res["scores"])
            proposals = res["candidates"]
            im = original(books[page["book"]][page["page"] - 1])
            assert fingerprint(im) == page["pixels"]
            ink = integral(np.asarray(im) < 160)
            refs = []
            for j, t in enumerate(target["rows"]):
                chosen = tuple(int(x * s) for x, s in zip(t["right"], im.size * 2, strict=True))
                truth = quality(target, j, proposals, im)
                for d, item in zip(truth, proposals, strict=True):
                    box = item["box"]
                    u = amount(ink, intersect(box, chosen))
                    d.update(
                        ink_recall=u / max(1, amount(ink, chosen)),
                        ink_precision=u / max(1, amount(ink, box)),
                    )
                refs.append(truth)
            for j, uid in enumerate(res["ids"]):
                q = keys.pop(uid)
                assert q["page"] == number
                truth = refs[q["row"]]
                real = q["case"] == "present"
                record_row = dict(
                    id=uid,
                    book=target["book"],
                    page=number,
                    form=q["method"],
                    real=real,
                    row=q["row"],
                    reachable=int(any(d["strict"] for d in truth)) if real else None,
                    options={},
                )
                for name in KEYS:
                    offset = res["best"][name][j]
                    scores = res["scores"][name][j]
                    assert len(scores) == len(proposals)
                    if offset is None:
                        assert not scores
                        v = -2.0
                    else:
                        v = scores[offset]
                        assert np.isfinite(v) and -1.01 <= v <= 1.01 and v == max(scores)
                    record_row["options"][name] = dict(
                        score=v,
                        choice=offset,
                        quality=truth[offset] if offset is not None and real else {},
                    )
                rows.append(record_row)
    assert not keys
    return frozen, rows


def measure(rows, name, cutoff):
    pts = Counter()
    for r in rows:
        pick = r["options"][name]
        emit = int(pick["score"] >= cutoff)
        if r["real"]:
            d = pick["quality"]
            pts["n"] += 1
            pts["accepted"] += emit
            pts["reachable"] += r["reachable"]
            pts["row_no_threshold"] += d.get("row", 0)
            pts["strict_no_threshold"] += d.get("strict", 0)
            for col in ("row", "iou", "tight", "strict", "ink_recall", "ink_precision"):
                pts[col] += d.get(col, 0) * emit
        else:
            pts["absent"] += 1
            pts["false"] += emit
    assert pts["n"] == pts["absent"] > 0
    return {
        **{
            k: pts[k]
            for k in (
                "n",
                "absent",
                "accepted",
                "false",
                "reachable",
                "row_no_threshold",
                "strict_no_threshold",
                "row",
                "strict",
                "tight",
            )
        },
        **{f"mean_{k}": pts[k] / pts["n"] for k in ("iou", "ink_recall", "ink_precision")},
        "strict_rate": pts["strict"] / pts["n"],
        "false_rate": pts["false"] / pts["absent"],
    }


def threshold(rows, k):
    """All score ties enter together. Unavailable proposals can never be accepted."""
    n = sum(not x["real"] for x in rows)
    ordered = sorted(
        [r for r in rows if r["options"][k]["choice"] is not None],
        key=lambda r: -r["options"][k]["score"],
    )
    best = 0, 0, LIMIT
    hits = wrong = 0
    for score, members in itertools.groupby(ordered, key=lambda r: r["options"][k]["score"]):
        for r in members:
            hits += r["options"][k]["quality"].get("strict", 0)
            wrong += int(not r["real"])
        if wrong * 20 > n:
            break
        best = max(best, (hits, -wrong, score))
    return best[-1]


def counts(rows, cutoffs):
    agg = {}
    for scope in (*BOOKS, "all"):
        chosen = rows if scope == "all" else [r for r in rows if r["book"] == scope]
        agg[scope] = {}
        for form in (*FORMS, "all"):
            part = chosen if form == "all" else [r for r in chosen if r["form"] == form]
            agg[scope][form] = {k: measure(part, k, v) for k, v in cutoffs.items()}
    return agg


def intervals(rows, cutoffs):
    p = sorted({(r["book"], r["page"]) for r in rows}, key=lambda b: (BOOKS.index(b[0]), b[1]))
    index = dict(zip(p, range(len(p)), strict=True))
    rng = np.random.default_rng(SEED)
    multiplicity = []
    for b in BOOKS:
        n = sum(name == b for name, i in p)
        multiplicity.append(rng.multinomial(n, np.full(n, 1 / n), size=10000))
    weights = np.concatenate(multiplicity, axis=1).astype("f8")
    contrasts = (("balanced/both", "free/both"),) + tuple(
        (key + "/both", other)
        for key in ("free", "balanced")
        for other in ("pixels", key + "/shape", key + "/letters")
    )
    out = {}
    for scope in (*BOOKS, "all"):
        out[scope] = {}
        for f in (*FORMS, "all"):
            values = np.zeros((len(p), len(KEYS) + 1))
            for r in rows:
                if not r["real"] or scope not in ("all", r["book"]) or f not in ("all", r["form"]):
                    continue
                s = values[index[r["book"], r["page"]]]
                s[-1] += 1.0
                for j, k in enumerate(KEYS):
                    d = r["options"][k]
                    s[j] += int(d["score"] >= cutoffs[k]) * d["quality"].get("strict", 0)
            draws = weights @ values
            est = draws[:, :-1] / draws[:, -1:]
            raw = values.sum(0)
            answer = {}
            for a, b in contrasts:
                h, t = KEYS.index(a), KEYS.index(b)
                answer[a + " minus " + b] = dict(
                    delta=(raw[h] - raw[t]) / raw[-1],
                    interval=np.quantile(est[:, h] - est[:, t], [0.025, 0.975]).tolist(),
                )
            out[scope][f] = answer
    return out


def controls(summary, ci, arm):
    key = arm + "/both"
    gates = {}
    for book in BOOKS:
        for form in FORMS:
            gates[book + "-" + form] = summary[book][form][key]["strict_rate"] >= (
                0.70 if form == "type" else 0.55
            )
        gates[book + "-absent"] = summary[book]["all"][key]["false_rate"] <= 0.10
    gates["over_pixels"] = ci["all"]["all"][key + " minus pixels"]["interval"][0] > 0
    return dict(
        usable=all(gates.values()),
        checks=gates,
        balanced_within_three_points=ci["all"]["all"]["balanced/both minus free/both"]["interval"][0]
        > -0.03,
    )


def main(split, pin):
    tick = time.perf_counter()
    cg = cpu()
    out = DECISION if split == "dev" else RESULT
    assert __debug__ and split in ("dev", "test") and not out.exists()
    frozen, rows = observations(split, pin)
    if split == "dev":
        cutoffs = {k: threshold(rows, k) for k in KEYS}
        summary = counts(rows, cutoffs)
        m = summary["all"]["all"]
        free = m["free/both"]["strict_rate"]
        balanced = m["balanced/both"]["strict_rate"]
        schedule = read(PUBLIC / "schedule.json")["models"]
        selected = (
            "balanced"
            if balanced >= free - 0.02 and schedule["free"]["learned"] > schedule["balanced"]["learned"]
            else "free"
        )
    else:
        x = read(DECISION)
        cutoffs = x["cutoffs"]
        selected = x["selected"]
        summary = counts(rows, cutoffs)
        prior = read(results(split) / "scores.json")
        for page in prior:
            for key, t in cutoffs.items():
                for j, (best, reported) in enumerate(
                    zip(page["best"][key], page["selections"][key], strict=True)
                ):
                    assert reported == (
                        best if best is not None and page["scores"][key][j][best] >= t else None
                    )
    ci = intervals(rows, cutoffs)
    path = SUBSET / (split + "-measurements.json.gz")
    with gzip.open(path, "wt") as ledger:
        json.dump(rows, ledger, allow_nan=False)
    witness = dict(
        grade_code=sha(Path(__file__)),
        predictor=frozen["predictor"],
        freeze=pin,
        challenge=frozen["challenge"],
        decision=frozen["decision"],
        fits=frozen["fits"],
        cutoffs=cutoffs,
        selected=selected,
        counts=summary,
        intervals=ci,
        ledger=sha(path),
        resource=receipt(cg, tick),
    )
    if split == "test":
        witness["qualification"] = controls(summary, ci, selected)
    write(out, witness)
    print(split, selected, summary["all"]["all"][selected + "/both"], sha(out), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
