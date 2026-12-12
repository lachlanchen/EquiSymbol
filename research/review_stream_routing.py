"""Replicate the earlier book annotation process on previously unenrolled pages."""

from __future__ import annotations

import argparse
from collections import Counter
import os
import time

import cv2
import numpy as np

from research.annotate_stream_plates import file, reviewed, propose
from research.review_stream_plates import reshape, verify
from research.stream_book_routing import OUT, DIR, BOOKS, roster, acquire, read, write, sha

CHANGES = DIR / "edits.json"
SUBJECTS = DIR / "heads.json"
CLOSED = OUT / "references.json"


def label(row, edits):
    image = acquire(row)
    pred = propose(row, image)
    original = file(row)
    if not original.is_file():
        write(original, pred)
    if pred != read(original):
        raise ValueError("Unreproducible proposal")
    changed = edits.get(str(row["ordinal"]), {})
    hits = reshape(np.asarray(image), pred["hits"], changed)
    result = dict(pred, hits=hits, edits=changed, original_sha256=sha(original))
    verify(row, result)
    return result


def review(pin, close=False):
    if CLOSED.exists():
        raise FileExistsError("Reference already frozen")
    cv2.setNumThreads(1)
    rows = roster("new", pin)
    start = time.perf_counter()
    edits = read(CHANGES) if CHANGES.exists() else {}
    totals = {name: Counter() for name in BOOKS}
    markers = []
    for row in rows:
        result = label(row, edits)
        target = reviewed(row)
        if close:
            if not target.is_file() or read(target) != result:
                raise ValueError("Review first")
        elif not target.is_file() or read(target) != result:
            if target.exists():
                record = DIR / "annotation-log"
                record.mkdir(exist_ok=True, parents=True)
                target.rename(record / (sha(target) + ".json"))
            write(target, result)
        boxes = result["hits"]
        count = totals[row["book"]]
        count["pages"] += 1
        count["empty"] += int(not boxes)
        count["marks"] += len(boxes)
        count["edited"] += int(bool(result["edits"]))
        count["ambiguous"] += sum(bool(x.get("uncertain")) for x in boxes)
        count.update(x["kind"] for x in boxes)
        markers.append(dict(id=row["id"], png=row["png"], marks=sha(target), proposals=sha(file(row))))
    print(totals)
    if close:
        subjects = read(SUBJECTS)
        assert list(subjects) == [r["id"] for r in rows if r["book"] in BOOKS[:2]]
        assert all(isinstance(a, str) and len(set(a)) == len(a) for a in subjects.values())
        write(
            CLOSED,
            dict(
                sources=pin,
                counts=totals,
                markers=markers,
                headings=sha(SUBJECTS),
                subjects=len(subjects),
                unknown=sum(not a for a in subjects.values()),
                edits=sha(CHANGES),
                code={
                    p: sha(p)
                    for p in (
                        "research/review_stream_routing.py",
                        "research/annotate_stream_plates.py",
                        "research/review_stream_plates.py",
                    )
                },
                seconds=time.perf_counter() - start,
                invocation=os.getenv("INVOCATION_ID"),
            ),
        )
        print("closed", sha(CLOSED))


def truth(source_pin, annotation_pin):
    if not annotation_pin or sha(CLOSED) != annotation_pin:
        raise ValueError("Unverified study")
    index = read(CLOSED)
    if (
        index["sources"] != source_pin
        or index["headings"] != sha(SUBJECTS)
        or index["edits"] != sha(CHANGES)
    ):
        raise ValueError("References changed")
    if any(sha(f) != k for f, k in index["code"].items()):
        raise ValueError("Changed review program")
    rows = roster("new", source_pin)
    out = {}
    for record, mark in zip(rows, index["markers"], strict=True):
        if (mark["id"], mark["png"], mark["marks"], mark["proposals"]) != (
            record["id"],
            record["png"],
            sha(reviewed(record)),
            sha(file(record)),
        ):
            raise ValueError("Unexpected page")
        out[record["id"]] = verify(record, read(reviewed(record)))["hits"]
    return out, read(SUBJECTS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source_pin")
    parser.add_argument("--close", action="store_true")
    opt = parser.parse_args()
    review(opt.source_pin, opt.close)
