"""Page-stratified cross-validation entirely within the first supervised inventory."""

from __future__ import annotations

import hashlib
import sys
import time
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import fitz
from PIL import Image
import numpy as np
from research.emit_stream_inline import cpu, receipt
from research.prepare_stream_entry_fit import TEACH, KIT
from research.questions_stream_entry import pack, native
from research.reserve_stream_entries import SUBSET, RESERVE, cache
from research.stream_entry_inventory import (
    PUBLIC,
    BOOKS,
    PARTS,
    donors,
    original,
    source,
    fingerprint,
    clip,
)
from research.stream_legend import sha, read, write

OUT = PUBLIC / "extent"
LOCAL = SUBSET / "extent"
PLAN = OUT / "plan.md"
REG = OUT / "reservation.json"
SPLITS = tuple(range(5))
DIMS = (640, 1024)


def ranks(data):
    positions = {}
    for book in BOOKS:
        order = sorted(
            (z["page"] for z in data if z["book"] == book),
            key=lambda n: hashlib.sha256(f"entry-extent/20261213/{book}/{n}".encode()).digest(),
        )
        for i, n in enumerate(order):
            if (book, n) in positions:
                raise ValueError("Duplicate page")
            positions[book, n] = i
    if len(positions) != len(data):
        raise ValueError("Missing source page")
    return positions


def division(data, k):
    if k not in SPLITS:
        raise ValueError("Unknown fold")
    positions = ranks(data)
    copies = Counter(q["word"] for p in data for q in p["rows"])
    assigned = {s: [] for s in PARTS}
    idx = 0
    for i, p in enumerate(data):
        d = (positions[p["book"], p["page"]] - 2 * k) % 10
        s = "test" if d < 2 else "dev" if d == 2 else "fit"
        rows = [
            dict(y, pair=idx + j)
            for j, y in enumerate(p["rows"])
            if s == "fit" or copies[y["word"]] == 1
        ]
        idx += len(p["rows"])
        if len(rows) >= 2:
            assigned[s].append(dict(p, rows=rows, page_id=i))
    seen = [set() for _ in range(4)]
    for s in PARTS:
        part = assigned[s]
        keys = [
            {p["pixels"] for p in part},
            {y["word"] for p in part for y in p["rows"]},
            {y["heading"] for p in part for y in p["rows"]},
            {y["pair"] for p in part for y in p["rows"]},
        ]
        for old, new in zip(seen, keys, strict=True):
            if old & new:
                raise ValueError("Cross-part collision")
            old.update(new)
        if s != "fit":
            donors(part)
            for p in part:
                for r in p["rows"]:
                    m = r["missing"]
                    if (
                        not m
                        or m["word"] not in keys[1]
                        or m["word"] in p["heads"]
                        or m["page"] == p["page"]
                    ):
                        raise ValueError("Missing control unavailable")
    return assigned


def qualify(rows):
    criteria = {}
    counts = {}
    for s, part in rows.items():
        counts[s] = {}
        for b in BOOKS:
            pages = [p for p in part if p["book"] == b]
            words = [r for p in pages for r in p["rows"]]
            counts[s][b] = dict(
                pages=len(pages),
                headings=len(words),
                short=sum(1024 * (r["right"][3] - r["right"][1]) < 24 for r in words),
            )
            if s != "fit":
                criteria[s + "/" + b] = len(pages) >= 8 and len(words) >= 40
        if s == "fit":
            criteria[s] = len(part) >= 200
    return counts, criteria


def materials(pin, teach):
    if not __debug__ or sha(PLAN) != pin or sha(TEACH) != teach:
        raise ValueError("Unrecognized study inputs")
    t = read(TEACH)
    assert t["source"] == sha("research/prepare_stream_entry_fit.py")
    assert t["pixels"] == sha("radial/stream_entry_pixels.py") and t["model"] == sha(
        "radial/stream_entry_vision.py"
    )
    assert (
        t["reservation"] == sha(RESERVE) and sha(SUBSET / "fit.json") == read(RESERVE)["ledgers"]["fit"]
    )
    for name, v in t["files"].items():
        assert sha(KIT / name) == v
    return t


def verify_all(data):
    # Read back the original arrays without constructing new training images.
    pages = np.load(KIT / "pages.npy", mmap_mode="r")
    coords = np.load(KIT / "boxes.npy", mmap_mode="r")
    labels = np.load(KIT / "labels.npy", mmap_mode="r")
    old = read(PUBLIC / "inventory.json")
    j = 0
    with ExitStack() as stack:
        books = {b: stack.enter_context(fitz.open(source(b))) for b in BOOKS}
        for b in BOOKS:
            assert sha(source(b)) == old["inputs"][b]
        for i, p in enumerate(data):
            im = original(books[p["book"]][p["page"] - 1])
            assert fingerprint(im) == p["pixels"]
            assert np.array_equal(np.asarray(im.resize(DIMS, Image.Resampling.LANCZOS)), pages[i])
            assert sha(cache(p)) == p["cache_sha256"]
            for col, r in enumerate(p["rows"]):
                assert (
                    fingerprint(clip(im, r["left"])) == r["heading"]
                    and fingerprint(clip(im, r["right"])) == r["answer"]
                )
                assert np.array_equal(np.float32(r["left"] + r["right"]), coords[i, col])
                assert "".join(chr(int(c) + 96) for c in labels[j] if c) == r["word"]
                j += 1
            assert (coords[i, len(p["rows"]) :] == -1).all()
    assert (len(pages), len(labels)) == (len(data), j)
    return dict(pages=len(pages), pairs=j)


def subset_specs(data, k, destination, joint):
    groups = division(data, k)
    counts, criterion = qualify(groups)
    if not all(criterion.values()):
        return dict(counts=counts, criteria=criterion, eligible=False)
    path = destination / str(k)
    path.mkdir()
    folder = {}
    for s, part in groups.items():
        if s == "fit":
            f = path / "training.json"
            a = [p["page_id"] for p in part]
            b = [r["pair"] for p in part for r in p["rows"]]
            assert len(set(a)) == len(a) and len(set(b)) == len(b)
            write(f, dict(pages=a, pairs=b))
            folder["fit"] = sha(f)
        else:
            sample = pack(s, part, joint, path)
            f = path / (s + ".json")
            write(f, part)
            folder[s] = dict(**sample, records=sha(f))
    return dict(counts=counts, criteria=criterion, eligible=True, parts=folder)


def main(pin, teach):
    start = time.perf_counter()
    cg = cpu()
    materials(pin, teach)
    assert not REG.exists() and not LOCAL.exists()
    data = read(SUBSET / "fit.json")
    provenance = verify_all(data)
    assert provenance == dict(pages=443, pairs=2671)
    joint = native()
    found = set()
    evidence = []
    for k in SPLITS:
        test = division(data, k)["test"]
        ids = {p["page_id"] for p in test}
        assert not ids & found
        found.update(ids)
    with tempfile.TemporaryDirectory(dir=SUBSET) as staging:
        path = Path(staging)
        for k in SPLITS:
            sub = subset_specs(data, k, path, joint)
            evidence.append(sub)
            print("part", k, sub["eligible"], sub["counts"], flush=True)
        path.rename(LOCAL)
    assert materials(pin, teach)
    files = (
        "research/prepare_stream_extent.py",
        "research/questions_stream_entry.py",
        "research/stream_entry_inventory.py",
        "radial/stream_entry_pixels.py",
        "radial/stream_dictionary.py",
    )
    report = dict(
        plan=pin,
        teaching=teach,
        verification=provenance,
        each=evidence,
        eligible=all(x["eligible"] for x in evidence),
        scripts={f: sha(f) for f in files},
        assessment_pages=len(found),
        alphabet=joint.vocab,
        resources=receipt(cg, start),
    )
    write(REG, report)
    print("done", sha(REG), report["resources"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
