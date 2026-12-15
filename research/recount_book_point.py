"""Recount from printed cells, rectangular addresses and the sealed answers.

The geometric and grade kernels here are independent of the generation, audit
and grading programs. Only the input authenticator is shared.
"""

from __future__ import annotations

from collections import Counter
import sys
from pathlib import Path

import numpy as np

from research.ilm_book_addresses import read, write, sha, check, HOME, CACHE, unpack, PREPARE
from research.ilm_book_training import data_path, LEDGER
from research.emit_book_point import begin, cost
from research.check_book_point import validated

STAT = HOME / "result.json"
TARGET = HOME / "recount.json"


def score(piece, item, tag, boxes):
    if not piece:
        return 0, 0
    source = piece["box"]
    printed = item[tag + "_box"]
    a, b, c, d = source
    left, top, right, bottom = printed
    u = max(min(c, right) - max(a, left), 0)
    v = max(min(d, bottom) - max(b, top), 0)
    area = u * v
    on_line = b <= (top + bottom) * 0.5 < d
    hit = (
        on_line
        and u / ((right - left) + (c - a) - u) >= 0.5
        and area / ((right - left) * (bottom - top) + (c - a) * (d - b) - area) >= 0.5
    )
    actual = [source]
    if "packet" in piece:
        first = piece["start"]
        actual = boxes[first : first + piece["width"]]
    centroids = [(0.5 * (x + z), 0.5 * (y + w)) for x, y, z, w in item[tag + "_cells"]]
    complete = all(any(x <= i < z and y <= j < w for x, y, z, w in actual) for i, j in centroids)
    return int(hit), int(complete)


def earliest(rect, line, entry, k):
    truth = np.array(entry[k + "_box"], dtype=np.float64)
    a, b, c, d = truth
    mid = (b + d) / 2
    best, best_ok, possible = -1.0, 0, 0
    indices = np.flatnonzero(
        (rect[:, 1] <= mid) & (rect[:, 3] > mid) & (rect[:, 0] < c) & (rect[:, 2] > a)
    )
    starts = set()
    for i in indices.tolist():
        starts.update(range(max(0, i - 31), i + 1))
    for start in sorted(starts):
        if rect[start, 0] >= c or rect[start, 1] > mid or rect[start, 3] <= mid:
            continue
        x, y, z, w = rect[start].tolist()
        for j in range(start, min(start + 32, len(rect))):
            if line[j] != line[start]:
                break
            p, q, r, s = rect[j]
            x = min(x, int(p))
            y = min(y, int(q))
            z = max(z, int(r))
            w = max(w, int(s))
            dist = min(z, c) - max(x, a)
            if z > c + 2 * (c - a):
                break
            if dist <= 0.0 or dist / (z - x + c - a - dist) < 0.5:
                continue
            both = dist * (min(w, d) - max(y, b))
            f = both / ((z - x) * (w - y) + (c - a) * (d - b) - both)
            if f > best:
                best = f
                best_ok = int(f >= 0.5)
            possible = max(possible, int(f >= 0.5))
    return possible, best_ok


def limits(rect, line, case):
    # The primary phase has horizontal, shared-height rows. Restrict the independent
    # loop to the neighborhood of printed ink only after checking that invariant.
    out = {}
    for key in ("heading", "date"):
        out[key], out["nearest_" + key] = earliest(rect, line, case, key)
    for pre in ("", "nearest_"):
        out[pre + "joint"] = out[pre + "heading"] * out[pre + "date"]
    return out


def hit(arms, item, roi):
    (x, y) = arms["parts"]
    a, b = score(x, item, "heading", roi)
    c, d = score(y, item, "date", roi)
    return {
        "heading": a,
        "date": c,
        "heading_cells": b,
        "date_cells": d,
        "joint": a * c,
        "both_cells": b * d,
        "both_returned": int(bool(x and y)),
    }


def direct(a, ask, gold, arm, raster):
    key = ask["id"]
    b = ask["next"]
    subject = a[key, True][arm]
    foil = a[key, False][arm]
    partner = a[b, True][arm]
    pos = hit(subject, ask, raster)
    q = hit(partner, gold[b], raster)
    w = hit(partner, ask, raster)
    o, p = map(lambda x: int(x is None), foil["parts"])
    return dict(
        **pos,
        negative=o * p,
        negative_heading=o,
        negative_date=p,
        switched=int(subject["parts"] != partner["parts"]),
        exchange=q["joint"],
        exchange_wrong=w["joint"],
        exchange_pair=pos["joint"] * q["joint"],
    )


def close(x, y):
    diff = abs(x - y)
    check(diff < 1.0e-12, "numerical agreement")
    return float(diff)


def panel_checks(report, counts):
    max_error = 0.0
    n = len(counts)
    grid = np.random.Generator(np.random.PCG64(20261229)).choice(n, size=(10000, n), replace=True)
    keys = report["methods"]
    for arm in keys:
        for k, entry in report["methods"][arm].items():
            raw = [row["grades"][arm][k] for row in counts]
            m = np.mean([r / d["n"] for r, d in zip(raw, counts, strict=True)])
            check(sum(raw) == entry["hits"], "wrong rate")
            max_error = max(
                max_error, close(m, entry["mean"]), close(sum(raw) / report["n"], entry["micro"])
            )
    checked = 0
    for kind, group in report["paired"].items():
        i, j = kind.split("/")
        for name, ci in group.items():
            delta = np.array([(r["grades"][i][name] - r["grades"][j][name]) / r["n"] for r in counts])
            lo, hi = np.quantile(delta[grid].mean(1), [0.025, 0.975])
            max_error = max(
                max_error, close(delta.mean(), ci["mean"]), close(lo, ci["lo"]), close(hi, ci["hi"])
            )
            checked += 1
    return checked, max_error


def main(pin):
    start = begin()
    check(not TARGET.exists() and sha(STAT) == pin, "grade commitment")
    data = read(STAT)
    native, files = validated(data["native"], data["audit"])
    roster = {v["page"]: v for v in read(LEDGER)["pages"]}
    public = HOME / "pagecounts.jsonl.gz"
    private = CACHE / "measurements.jsonl.gz"
    check(data["pages"] == sha(public) and data["measurements"] == sha(private), "tables")
    stored = list(unpack(private))
    rows = {(r["face"], r["id"]): r for r in stored}
    published = {(r["page"], r["face"]): r for r in unpack(public)}
    check(len(rows) == len(stored), "duplicates")
    seen = set()
    checks = Counter()
    error = 0.0
    for part in ("dev", "test"):
        path = CACHE / (part + ".references.jsonl.gz")
        check(read(PREPARE)["private"][path.name] == sha(path), "references")
        for leaf in unpack(path):
            num = leaf["pdf_page"]
            gold = {r["id"]: r for r in leaf["entries"]}
            with np.load(data_path(roster[num])) as f:
                rect = f["phase_boxes"]
                line = f["phase_lines"]
            same = np.diff(line) == 0
            check(
                np.all(rect[:-1, 2][same] == rect[1:, 0][same])
                and np.array_equal(rect[:-1, 1::2][same], rect[1:, 1::2][same]),
                "row invariant",
            )
            possible = {k: limits(rect, line, r) for k, r in gold.items()}
            replies = list(unpack(files[num]))
            view = rect.tolist()
            for face in ("ordinary", "serif"):
                record = published[num, face]
                raw = {(r["id"], r["positive"]): r["arms"] for r in replies if r["face"] == face}
                caps = Counter()
                totals = {arm: Counter() for arm in native["methods"]}
                for key, entry in gold.items():
                    target = rows[face, key]
                    seen.add((face, key))
                    check(target["possible"] == possible[key], "projection")
                    caps.update(possible[key])
                    checks["keys"] += 1
                    for arm in native["methods"]:
                        result = direct(raw, entry, gold, arm, view)
                        check(result == target["grades"][arm], "grade")
                        checks["condition_pairs"] += 1
                        checks["checks"] += len(result)
                        totals[arm].update(result)
                check(totals == record["grades"] and caps == record["possible"], "page totals")
    check(seen == set(rows), "coverage")
    for tag, d in data["panels"].items():
        part, face = tag.split("/")
        subset = [r for r in published.values() if r["face"] == face and r["split"] == part]
        checked, drift = panel_checks(d, subset)
        error = max(error, drift)
        checks["intervals"] += checked
    write(
        TARGET, dict(grade=pin, code=sha(Path(__file__)), measures=checks, error=error, cost=cost(start))
    )
    print(sha(TARGET), checks, error)


if __name__ == "__main__":
    main(*sys.argv[1:])
