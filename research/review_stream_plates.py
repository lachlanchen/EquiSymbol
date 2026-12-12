"""Tighten drawn boxes, preserve review history, and close reference marks."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import cv2

from research.annotate_stream_plates import PIN, WORK, NAMES, file, reviewed, all_sources, tight, tag, propose
from research.stream_plate_sources import PUBLIC, BOOKS, acquire, sha, read, write

INDEX = PUBLIC / "annotations.json"


def frame(g, x, y, k):
    # Only the private drawing tool knows the physical rule dimensions.
    cell = g[y - 72 : y + 72, x - 63 : x + 63]
    level = np.maximum(0.0, 220.0 - cell.astype(np.float32)) / 220.0

    def edge(arr, mid, search):
        a, b = mid - search, mid + search + 1
        v = arr[a:b] - 0.05 * np.abs(np.arange(a, b) - mid)
        return a + int(v.argmax())

    horizontal = level[:, 23:104].mean(1)
    vertical = level[20:125].mean(0)
    x1 = edge(vertical, 63 - 43, 5)
    x2 = edge(vertical, 63 + 43, 5)
    y1 = edge(horizontal, 72 - 30 if k == "head" else 72 - 56, 5)
    y2 = edge(horizontal, 72 + 56 if k == "head" else 72 + 30, 5)
    roi = [x + x1 - 60, y + y1 - 69, x + x2 - 65, y + y2 - 74]
    b = tight(g, roi)
    if b is None or min(b[2] - b[0], b[3] - b[1]) < 5:
        raise ValueError((k, x, y, b))
    return dict(box=b, room=roi, at=[x, y], kind=k)


def enclose(g, roi):
    return tag(tight(g, roi), "strip", room=roi)


def reshape(g, orig, adjust=None):
    a = adjust or {}
    remove = {int(k) for k in a.get("drop", {})}
    flip = {int(k): t for t in ("head", "box") for k in a.get(t, [])}
    moved = {int(k): v for k, v in a.get("move", {}).items()}
    if not (set(moved) | remove | set(flip)) <= set(range(len(orig))):
        raise ValueError("Unknown marking number")
    out = []
    for j, r in enumerate(orig):
        if j in remove:
            continue
        if r["kind"] in ("head", "box"):
            s = frame(g, *moved.get(j, r["at"]), flip.get(j, r["kind"]))
        else:
            s = dict(r)
            s.pop("stage", None)
            if s["kind"] == "strip":
                # Grow a clipped stroke at the quotation strip's upper edge.
                x, y, u, v = s["box"]
                if y - r["at"][1] <= -91:
                    line = (
                        g[y - 36 : y, min(x + 1, r["at"][0] - 45) : max(u, r["at"][0] + 45)] < 176
                    ).sum(1)
                    white = np.flatnonzero(np.convolve(line, [1, 1, 1], "valid") <= 1)
                    if len(white):
                        top = y - 36 + int(white[-1]) + 1
                        s["box"] = tight(
                            g, (min(x, r["at"][0] - 45), top, max(u, r["at"][0] + 45), v + 1), 6
                        )
        s["original"] = j
        out.append(s)
    for x, y, k in a.get("add", []):
        out.append(frame(g, x, y, k))
    for roi in a.get("strip", []):
        out.append(enclose(g, roi))
    for roi in a.get("column", []):
        out.append(tag(tight(g, roi, 10), "column"))
    for j, b in a.get("override", {}).items():
        out[int(j)]["box"] = tight(g, b)
    for j in a.get("ambiguous", []):
        out[j]["uncertain"] = True
    if len(set(tuple(r["box"]) for r in out)) != len(out):
        raise ValueError("Duplicate drawing label")
    return out


def verify(row, entry):
    w, h = row["size"]
    assert entry["page"] == row["id"] and entry["png"] == row["png"]
    assert entry["original_sha256"] == sha(file(row))
    for hit in entry["hits"]:
        left, top, right, bottom = hit["box"]
        assert hit["kind"] in NAMES and 0 <= left < right <= w and 0 <= top < bottom <= h
    return entry


def apply(part):
    if INDEX.exists():
        raise FileExistsError(INDEX)
    updates = read(WORK / "edits.json")[part]
    pieces = all_sources()[part]
    groups = {}
    for row in pieces:
        rec = read(file(row))
        f = reviewed(row)
        a = updates.get(str(row["ordinal"]), {})
        hits = reshape(np.asarray(acquire(row)), rec["hits"], a)
        entry = dict(rec, hits=hits, edits=a, original_sha256=sha(file(row)))
        verify(row, entry)
        if f.exists() and read(f) != entry:
            archive = WORK / "review-log"
            archive.mkdir(parents=True, exist_ok=True)
            f.rename(archive / (sha(f) + ".json"))
        if not f.exists():
            write(f, entry)
        groups.setdefault(row["book"], Counter()).update(hit["kind"] for hit in hits)
    print(part, groups)


def lock():
    if INDEX.exists():
        raise FileExistsError(INDEX)
    data = all_sources()
    edits = read(WORK / "edits.json")
    results = {}
    for part in ("fit", "dev", "test"):
        tally = {key: Counter() for key in BOOKS}
        stamps = []
        for row in data[part]:
            group = tally[row["book"]]
            f = reviewed(row)
            entry = verify(row, read(f))
            boxes = entry["hits"]
            # Re-run on the original raster. Old unverified stage names
            # from early column proposals have no role in the reference.
            scan = acquire(row)
            boxes2 = reshape(np.asarray(scan), propose(row, scan)["hits"], entry["edits"])
            if boxes2 != boxes:
                raise ValueError("Cannot reproduce " + row["id"])
            group["pages"] += 1
            group["empty"] += int(not boxes)
            group["specimens"] += len(boxes)
            group["uncertain"] += sum(bool(x.get("uncertain")) for x in boxes)
            group["edited_pages"] += int(bool(entry["edits"]))
            assert entry["edits"] == edits[part].get(str(row["ordinal"]), {})
            for kind in NAMES:
                group[kind] += sum(x["kind"] == kind for x in boxes)
            for name, changes in entry["edits"].items():
                group["revision_" + name] += len(changes)
            stamps.append(dict(id=row["id"], source=row["png"], review=sha(f), proposal=sha(file(row))))
        results[part] = dict(totals=tally, marks=stamps)
        print(part, tally)
    write(
        INDEX,
        dict(
            sources=PIN,
            partitions=results,
            edits=sha(WORK / "edits.json"),
            procedure={
                str(p): sha(p)
                for p in (
                    Path(__file__).relative_to(Path.cwd()),
                    Path("research/annotate_stream_plates.py"),
                )
            },
            note="Machine proposals, model review. All development and test overlays checked before model training.",
        ),
    )
    print(sha(INDEX))


def marked_sources(part, expected):
    if expected != sha(INDEX):
        raise ValueError("Reference digest")
    receipt = read(INDEX)
    if receipt["sources"] != PIN:
        raise ValueError("Source digest")
    stamps = receipt["partitions"][part]["marks"]
    for row, mark in zip(all_sources()[part], stamps, strict=True):
        if (row["id"], row["png"], sha(reviewed(row)), sha(file(row))) != (
            mark["id"],
            mark["source"],
            mark["review"],
            mark["proposal"],
        ):
            raise ValueError("Changed annotation")
        yield row, verify(row, read(reviewed(row)))["hits"]


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["fit", "dev", "test", "lock"])
    a = parser.parse_args()
    if a.split == "lock":
        lock()
    else:
        apply(a.split)
