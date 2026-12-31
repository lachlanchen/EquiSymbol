"""Which exact located quotations exist in the working ink? No forward pass."""

from pathlib import Path
from time import perf_counter
from collections import Counter
import json
import os
import sys
import numpy as np

from radial.stream_selection_input import INTERVAL
from .nhc import sha, checked, dump, ROOT, PUBLIC
from .nhc_read import RUN, PANEL
from .nhc_panel import clean
from .nhc_score import align, recovered
from .browser import information


def intervals(chars, boxes, reference, width):
    """Remove intervals that cannot reach both 4/5 thresholds by counting.

    A successful assignment needs >= ceil(4*n/5) one-to-one matches. Each
    matched query point lies within the expanded reference rectangle of some
    reference mark. Counting such points without resolving collisions gives
    an upper bound. Matches cannot exceed n, whatever the assignment.
    """
    n, m = len(reference), len(chars)
    assert width >= 1 and n and m == len(boxes)
    target = np.asarray(reference, np.float64)
    centers = (target[:, :2] + target[:, 2:]) / 2
    rc = (target[:, 2:] - target[:, :2]) / 2 + (target[:, 3:] - target[:, 1:2]) / 4
    xy = np.asarray(boxes, np.float64)
    c = (xy[:, :2] + xy[:, 2:]) / 2
    mask = np.array([ch is None or not ch.isspace() for ch in chars])
    ok = (np.abs(c[:, None, :] - centers[None, :, :]) <= rc[None, :, :]).all(2).any(1)
    good = np.cumsum(np.r_[False, ok & mask], dtype=np.int64)
    count = np.cumsum(np.r_[False, mask], dtype=np.int64)
    for size in range(1, min(m, width) + 1):
        a = good[size:] - good[:-size]
        k = count[size:] - count[:-size]
        for i in np.flatnonzero(
            (a * 5 >= 4 * n) & (a * 5 >= 4 * k) & (4 * k <= 5 * n)
        ).tolist():
            j = i + size
            z = c[i:j][mask[i:j]]
            pairs = align(z, target)
            v = len(pairs)
            if v * 5 >= 4 * max(n, len(z)):
                yield i, j


def assess(chars, boxes, key, width=INTERVAL):
    t = clean(key["text"])
    assert t
    first = None
    wanted = None
    possible = good = 0
    for i, j in intervals(chars, boxes, key["boxes"], width):
        possible += 1
        if first is None:
            first = [i, j]
        span = chars[i:j]
        if None not in span and clean("".join(span)) == t:
            good += 1
            if wanted is None:
                wanted = [i, j]
    return dict(near=possible, match=good, first=first, joint=wanted)


def view(folder, meta, name):
    cell, _ = recovered(meta, folder, name)
    assert len(cell.characters) == len(cell.ink)
    return cell


def one(r, key, q, typed):
    assert r["view"] == "both" and r["id"] == q["id"] == key["id"] == typed["id"]
    assert typed["view"] == "type" and r["query"] == q["ink"] and r["page"] == q["page"]
    assert r["folder"] == "both-" + r["id"] and r["error"] is None
    d = RUN / r["folder"]
    doc = json.loads(checked(d / "record.json", r["packet"]))
    strips = doc["strips"]
    raw = view(d, doc, "page")
    work = view(d, doc, "view") if "view" in strips else raw
    answer = view(d, doc, "answer")
    question = view(d, doc, "question")
    assert (
        len(work.ink) == len(raw.ink) == r["page_marks"]
        and r["answer"] == strips["answer"]["packet"]
    )
    if r["quote"]:
        assert work.ink.cells[r["start"] : r["stop"]] == answer.ink.cells
        assert r["stop"] - r["start"] <= INTERVAL
    result = assess(work.characters, strips["page"]["boxes"], key)
    assert not r["located"] or result["near"]
    assert not r["hit"] or result["match"]
    if r["hit"]:
        kind = "recovered"
    elif result["match"]:
        kind = "selection"
    elif result["near"]:
        kind = "spelling"
    else:
        kind = "location"
    interpreted = None if question.unidentified else "".join(question.characters)
    return dict(
        id=r["id"],
        kind=kind,
        question=bool(interpreted and clean(interpreted) == clean(q["question"])),
        typed=typed["exact"],
        located=r["located"],
        correct=r["hit"],
        **result,
    )


def main(pin):
    start = perf_counter()
    assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES", "") in ("", "-1")
    os.umask(0o077)
    official = json.loads(checked(PUBLIC / "reports-result.json", pin))
    trial = json.loads(checked(PUBLIC / "applications.json", official["applications"]))
    assert official["verified"] and trial["panel"] == PANEL
    cases = json.loads(checked(PUBLIC / "questions.json", PANEL))
    keys = json.loads(checked(ROOT / "keys.json", cases["reference"]))
    rows = json.loads(checked(ROOT / "judgments.json", official["rows"]))
    by = {m: [r for r in rows if r["view"] == m] for m in ["both", "type"]}
    assert len(rows) == 104 and len(keys) == 26
    rec = [
        one(*x)
        for x in zip(by["both"], keys, cases["questions"], by["type"], strict=True)
    ]
    assert sum(r["correct"] for r in rec) == official["table"]["both"]["hit"]
    assert sum(r["typed"] for r in rec) == official["table"]["type"]["exact"]
    totals = dict(
        n=len(rec),
        located=sum(bool(x["near"]) for x in rec),
        reachable=sum(bool(x["match"]) for x in rec),
    )
    details = {}
    for k in ["recovered", "selection", "spelling", "location"]:
        subset = [x for x in rec if x["kind"] == k]
        counts = Counter((x["question"], x["typed"]) for x in subset)
        details[k] = dict(
            n=len(subset),
            question=sum(int(x["question"]) for x in subset),
            typed=sum(int(x["typed"]) for x in subset),
            both=counts[True, True],
        )
    rowpin = dump(ROOT / "address-audit.json", rec)
    budget = information(os.getpid())
    elapsed = perf_counter() - start
    assert (
        elapsed < 600
        and budget["memory.max"] <= 2 << 30
        and budget["memory.swap.max"] == 0
    )
    out = dict(
        rows=rowpin,
        original=pin,
        plan=sha(PUBLIC / "address-limit.md"),
        width=INTERVAL,
        files={
            str(f): sha(f)
            for f in (
                Path(__file__),
                Path("research/visual_desk/nhc_panel.py"),
                Path("research/visual_desk/nhc_score.py"),
                Path("radial/stream_selection_input.py"),
            )
        },
        counts=totals,
        subsets=details,
        verified=True,
        resources=budget,
        seconds=elapsed,
    )
    print(totals, details, dump(PUBLIC / "address-limit.json", out))


if __name__ == "__main__":
    main(*sys.argv[1:])
