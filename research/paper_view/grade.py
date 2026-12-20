"""Read held entities only after both studies have frozen every native answer."""

from __future__ import annotations
from itertools import zip_longest
import sys
from research.paired_fields import closure, sources
from . import metrics, verify
from .study import (
    FILES,
    D,
    R,
    ARMS,
    PAGES,
    QUESTIONS,
    pair,
    c,
    obtain,
    seal,
    start,
    roster,
)


def annotations():
    import pyarrow.parquet as pq

    table = pq.ParquetFile(sources.download.corpus("test"))
    rows = table.read(
        columns=["key", "image_size", "entities.date", "entities.total", "bboxes"],
        use_threads=False,
    ).to_pylist()
    if len(rows) != 361:
        raise ValueError("Incomplete field archive")
    return rows


def bind(pin, paired):
    frozen = obtain("freeze", pin)
    info = obtain("emit", frozen["emit"])
    for k, d in info["files"].items():
        c.check(D / k, d)
    if (
        set(info["files"]) != set(FILES)
        or frozen["counts"]["pages"] != PAGES
        or frozen["counts"]["requests"] + frozen["counts"]["reused"] != 8 * PAGES
    ):
        raise ValueError("Partial physical ledger")
    bank, _ = closure.authenticated(paired)
    images = [
        item
        for g in bank.src["panel"]
        if g["topic"] == "form" and g["lang"] == "en"
        for item in g["images"]
    ]
    if images != roster():
        raise ValueError("Different original pages")
    return info, images


def grade(pin, paired):
    info, images = bind(pin, paired)
    old = set(k["rgb"] for k in sources.sheets("train"))
    if len(old) != 621:
        raise ValueError("Different training cohort")
    labels = annotations()
    for row, receipt in zip_longest(verify.records(info), images):
        src = row["scan"]
        y = labels[src["ordinal"]]
        if src != receipt or c.digest(str(y["key"])) != src["key"]:
            raise ValueError("Different key or receipt")
        scores = {}
        boxes = {}
        truth = y["entities"] or {}
        targets = {q: truth.get(q) for q in QUESTIONS}
        size = y["image_size"]
        for key in ARMS:
            call = verify.logical(row, key)
            scores[key] = metrics.metrics(call, targets)
            decision = call["field"]
            if decision["size"] != [size["width"], size["height"]]:
                raise ValueError("Different image orientation")
            boxes[key] = metrics.geometry(
                decision["size"], decision["box"], y["bboxes"], call["original"]
            )
        chosen = verify.logical(row, "paper")["field"]
        if chosen["box"] != verify.logical(row, "light")["field"]["box"]:
            raise ValueError("Adaptive target changed with resolution")
        yield dict(
            i=row["i"],
            key=src["key"],
            overlap=src["rgb"] in old,
            changed=chosen["status"] == "paper",
            missing=any(not pair.clean(v) for v in targets.values()),
            reused=any("shared" in a for a in row["arms"].values()),
            scores=scores,
            boxes=boxes,
        )


def main(pin, paired):
    tick = start("result")
    data = list(grade(pin, paired))
    if sum(r["overlap"] for r in data) != 8:
        raise ValueError("Expected eight overlaps")
    result = metrics.aggregate(data)
    digest = c.rows(D.parent / "scores.jsonl.gz", data)
    print(result["decision"], result["changed"]["n"], flush=True)
    seal(
        "result",
        tick,
        dict(freeze=pin, paired=paired, private=digest, **result),
        [R / "grade.py", R / "verify.py", R / "metrics.py", pair.R / "closure.py"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
