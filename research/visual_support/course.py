"""Reindex the earlier training alphabet by pixel identity. No answer joins."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from radial.ilm.paper import BookInput
from research.glyph_law.inputs import bounds
from research.emit_stream_inline import receipt
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows
from research.visual_evidence import project, sources, thresholds
from research.question_change import paths

HOME = Path(".local/stream-v1/visual-support")
OUT = Path("evidence/stream-v1/visual-support")
HERE = Path("research/visual_support")
BASE = HOME.parent / "visual-phrases/bound/model.json"
BOUND = "93ca2c688c1c233b5423ff34fb0513e1e3acf10325d006782480fd47bc0a15fc"
RULE = "35b5ac4a4488bfd695e60fc7e2766c3a7324d81bfb1e397c308e06dcaa6f0965"
PLAN = "e27d488f9a99df7a178eeaebcc8eabe4c62a01d8f3877d2657284c5fcc7e5138"
POP = "56ee7ed383e10c0a12b6befcdd6c2143c2e535b8a9d07be3d7e840d7f0dba9ce"
SIZES = {"train": 83148, "calibration": 10454}
PROJECTION = HOME / "course.npz"
SUMMARY = OUT / "course.json"


def codes(*files):
    return {str(p): sha(p) for p in files}


def pin(p, k):
    if not __debug__ or not isinstance(k, str) or sha(p) != k:
        raise ValueError("Require independent receipt for " + str(p))
    return k


def binding():
    pin(OUT / "protocol.md", RULE)
    pin(BASE, BOUND)
    for a in read(BASE)["files"].values():
        pin(BASE.parent / a["path"], a["sha256"])
    for k, a in read(BASE)["alphabet"].items():
        pin(k, a["sha256"])
    snap = project.verify(PLAN)
    assert snap["population"] == POP and read(BASE)["parameters"] == 20519132
    pin(sources.OUT, POP)
    pin(paths.POPULATION, sources.PRIOR)
    return dict(
        protocol=RULE,
        reader=BOUND,
        course=PLAN,
        population=POP,
        previous=sources.PRIOR,
        code=codes(
            HERE / "course.py",
            "research/visual_evidence/thresholds.py",
            "research/stream_exam_kit.py",
            "equisymbol/phrase_runs.py",
            "equisymbol/phrase_runs.cpp",
        ),
    )


def dataset(pin_):
    pin(SUMMARY, pin_)
    desc = read(SUMMARY)
    assert desc["bindings"] == binding()
    pin(PROJECTION, desc["private"])
    with np.load(PROJECTION, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def fingerprint(s):
    return sha256(s.encode("utf-8")).digest()


def main(rule):
    start = perf_counter()
    root = bounds(4, False)
    if rule != RULE or SUMMARY.exists() or PROJECTION.exists():
        raise ValueError("Supply the fixed question and a clean target")
    auth = binding()
    population = read(sources.OUT)
    seen = set()
    ids = {}
    for a, b in SIZES.items():
        n = 0
        for r in project.rows(a, population):
            seen.update(r["question"])
            seen.update(r["passage"])
            n += 1
        assert n == b
    previous = read(paths.POPULATION)
    keys = ("question", "passage")
    for k in keys:
        ids[k] = set()
    count = 0
    for r in load_rows(paths.COURSE / "rows.jsonl.gz", previous["private"]["rows.jsonl.gz"]):
        for k in keys:
            ids[k].add(fingerprint(r[k]))
        count += 1
    assert count == 335002
    # Recover the exact order in the existing supervised optical bank.
    table = BookInput("trained").symbols.alphabet.spelling
    glyphs = [table.cell(s) for s in sorted(seen)]
    names = [sha256(g.rgba).hexdigest() for g in glyphs]
    file = BASE.parent / read(BASE)["files"]["phrases"]["path"]
    image = read(file)["hashes"]
    vocab = {h: i + 1 for i, h in enumerate(image)}
    address = np.asarray([0] + [vocab.get(h, 0) for h in names], "<u2")
    positions = {ord(s): i + 1 for i, s in enumerate(sorted(seen))}
    bank = np.load(project.BASE / "bank.npy", allow_pickle=False)
    assert len(address) == len(names) + 1 and len(names) == len(set(names))
    assert bank.shape == (len(address), 384) and np.isfinite(bank).all()
    assert len(vocab) == len(image) == 11190 and all(g.width == g.height == 32 for g in glyphs)
    keep = thresholds.filtered(project.rows("calibration", population))
    take = np.asarray(sorted(keep), "<i4")
    assert len(take) == 658
    stats = {}
    for part in SIZES:
        location = project.BASE / part
        index = np.fromfile(location / "index", paths.INDEX)
        labels = np.fromfile(location / "sites", "<i4")
        marks = np.memmap(location / "keys", "<u2", "r")
        assert len(index) == SIZES[part]
        hits = Counter()
        overlap = Counter()
        for j, (r, row) in enumerate(zip(project.rows(part, population), index, strict=True)):
            lang = r["language"]
            clip = r["question"] + r["passage"]
            p = int(row["start"])
            code = clip.translate(positions).encode("utf-16le", "surrogatepass")
            assert marks[p : p + len(clip)].tobytes() == code and sources.LANG[int(row["group"])] == lang
            label = int(row["address"])
            assert labels[label : label + int(row["count"])].tolist() == project.sites(r)
            if part == "calibration" and j not in keep:
                continue
            key = lang + ("_absent" if r["absent"] else "_present")
            hits[key] += 1
            mask = tuple(fingerprint(r[k]) in ids[k] for k in keys)
            for k, z in zip(keys, mask, strict=True):
                if z:
                    overlap[key + "_" + k] += 1
            if all(mask):
                overlap[key + "_both_fields_seen"] += 1
        assert sum(hits.values()) == (len(index) if part == "train" else len(keep))
        if part == "calibration":
            assert not overlap
        stats[part] = dict(
            before=len(index),
            kept=sum(hits.values()),
            labels=dict(hits),
            exact_field_overlap=dict(overlap),
            marks_before_filter=int(len(marks)),
            unknown_before_filter=int(np.count_nonzero(address[marks] == 0)),
        )
    HOME.mkdir(exist_ok=True, parents=True)
    with PROJECTION.open("xb") as f:
        np.savez(f, address=address, calibration=take)
    body = dict(
        bindings=auth,
        prior_rows=count,
        shapes=len(seen),
        matched=int(np.count_nonzero(address)),
        splits=stats,
        private=sha(PROJECTION),
        cost=receipt(root, start),
    )
    write(SUMMARY, body)
    print(sha(SUMMARY), json.dumps(stats), body["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
