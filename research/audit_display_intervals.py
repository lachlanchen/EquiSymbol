"""Separate scalar enumeration for the corrected training rectangles, before model fitting."""

from pathlib import Path
import sys
from unittest.mock import patch
import fitz
import numpy as np
from research import (
    ilm_display_intervals as test,
    ilm_display_geometry as display,
    audit_biography_optics as raw,
    ilm_biography_optics as optical,
)
from research.ilm_biography_data import check, sha, read, unpack, write

OUT = display.HOME / "geometry.json"
IMAGE = display.FOLDER / "review.png"


def replay(file, observed, entry):
    positions = 0
    for s in observed["states"]:
        actual = observed["states"][s]
        if s == "empty":
            continue
        boxes = file[s + "-boxes"].tolist()
        lines = file[s + "-lines"].tolist()
        for individual, loc in zip(entry["entries"], actual["locations"], strict=True):
            check(individual["id"] == loc["id"], "source entry")
            for k in display.KEYS:
                val = raw.scalar(
                    boxes,
                    lines,
                    individual[k + "_box"],
                    individual[k + "_cells"],
                    [] if k == "heading" else individual["extra"],
                )
                ref = dict(loc[k])
                delta = abs(val.pop("iou") - ref.pop("iou"))
                check(delta < 1.0e-12 and val == ref, "scalar enumeration differs")
                positions += 1
    return positions


def run(pin):
    start = optical.begin()
    registered = test.verified(pin)
    before = read(raw.OUT)
    check(
        not OUT.exists() and not IMAGE.exists() and before["review"]["image"] == sha(raw.PRIVATE),
        "original replay",
    )
    rows = list(unpack(test.PLACES))
    counts, decision = raw.count(rows)
    check(counts == registered["counts"] and decision == registered["decision"], "totals")
    tag = decision["choice"] or max(counts, key=lambda k: counts[k]["joint"])
    good, bad = [], []
    positions = 0
    for n, (data, row) in enumerate(zip(unpack(display.FIXED), rows, strict=True)):
        leaf = row["page"]
        path = optical.FOLDER / f"{leaf}.npz"
        check(data["page"] == leaf and sha(path) == row["address"], "archive")
        stamp = row["cameras"][tag]
        for e, u in zip(data["entries"], row["states"][stamp]["locations"], strict=True):
            done = bool(u["heading"]["hit"] and u["date"]["hit"])
            sample = good if done else bad
            if len(sample) < 4:
                sample.append(("joint" if done else "miss", e, leaf, u, stamp))
        if n < 24:
            with np.load(path, allow_pickle=False) as file:
                positions += replay(file, row, data)
    with fitz.open(display.source.BOOK) as doc, patch.object(raw, "PRIVATE", IMAGE):
        visual = raw.sample(doc, good + bad, tag)
    check(
        sha(raw.PRIVATE) == before["review"]["image"] and sha(IMAGE) == visual["image"],
        "separate contact sheets",
    )
    check(positions == before["locations"] and test.verified(pin) == registered, "checked prefix")
    write(
        OUT,
        dict(
            original=pin,
            implementation=sha(Path(__file__)),
            counts=counts,
            decision=decision,
            views=before["views"],
            locations=positions,
            review=visual,
            cost=optical.cost(start, 900),
        ),
    )
    print(sha(OUT), positions, decision)


if __name__ == "__main__":
    run(*sys.argv[1:])
