"""Reproject corrected directed em labels on *unchanged* whole-page camera grids."""

from collections import Counter
from pathlib import Path
import sys
import numpy as np

from research import ilm_display_geometry as display, ilm_biography_optics as opt
from research.ilm_biography_data import code, pack, unpack, sha, read, write, check

TARGET = display.HOME / "optical.json"
PLACES = display.FOLDER / "locations.jsonl.gz"


def apply(original, request):
    page = request["page"]
    check(page == original["page"] and original["group"] == request["group"], "row")
    path = opt.FOLDER / f"{page}.npz"
    check(sha(path) == original["address"], "missing original")
    row = dict(original, states={})
    people = request["entries"]
    with np.load(path, allow_pickle=False) as data:
        for tag in original["states"]:
            if tag == "empty":
                grid = None
                cells = 0
            else:
                grid = opt.Grid(data[tag + "-boxes"], data[tag + "-lines"])
                check(tag == opt.digest(grid.boxes.tobytes() + grid.lines.tobytes()), "cells")
                cells = len(grid.lines)
            locs = [opt.teacher(grid, r, r["extra"]) for r in people]
            before = original["states"][tag]
            check(
                cells == before["cells"]
                and [i["id"] for i in locs] == [i["id"] for i in before["locations"]],
                "same cells and people",
            )
            row["states"][tag] = dict(cells=cells, locations=locs)
    return row


def run(pin):
    t = opt.begin()
    r = display.verified(pin)
    check(not TARGET.exists() and not PLACES.exists(), "previous measurement")
    counts = {k: Counter() for k in opt.TAGS}
    rows = []
    for earlier, request in zip(unpack(opt.RETURNS), unpack(display.FIXED), strict=True):
        row = apply(earlier, request)
        rows.append(row)
        for k, tag in row["cameras"].items():
            item = row["states"][tag]
            counts[k].update(opt.totals(item["locations"]))
            counts[k].update(pages=1, cells=item["cells"], missing=int(tag == "empty"))
    check(all(v["entries"] == 1385 and v["pages"] == 673 for v in counts.values()), "all fit cases")
    choice = opt.decide(counts)
    check(display.verified(pin) == r, "binding drift")
    pack(PLACES, rows)
    check(code(list(unpack(PLACES))) == code(rows), "archive")
    write(
        TARGET,
        dict(
            proof=pin,
            program=sha(Path(__file__)),
            previous=r["bindings"]["geometry"],
            counts=counts,
            decision=choice,
            ledger=sha(PLACES),
            cost=opt.cost(t),
        ),
    )
    print(sha(TARGET), choice)


def verified(pin):
    check(sha(TARGET) == pin, "optical result")
    report = read(TARGET)
    ref = display.verified(report["proof"])
    check(
        sha(PLACES) == report["ledger"]
        and sha(Path(__file__)) == report["program"]
        and ref["bindings"]["geometry"] == report["previous"],
        "layout changed",
    )
    return report


if __name__ == "__main__":
    run(*sys.argv[1:])
