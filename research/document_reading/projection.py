"""Prepare a training-only, page-disjoint, two-resolution view of the original collection."""

from __future__ import annotations
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import gzip
import json
import os
import shutil
import sys

import cv2
import numpy as np
import pyarrow.parquet as pq

from equisymbol import scan_pixels as px
from research.stream_legend import read, sha, write
from . import archives as a
from . import geometry as g

DESIGN = "f2fa347bfec43c9df3d127b0e34dbf58b1584d5668a8389ece0442cbd84bf1e9"
SUMMARY = "2fecafa7a612a0ca6ed30a90863244a28161032049ee49f6e3c096db8178eec7"
FOLDER = a.PRIVATE / "projection"
OUT = a.PUBLIC / "projection.json"
DATA = ("page.u8", "owner.i16", "box.f32", "crops.u8", "codes.u8", "order.jsonl.gz")
UBOX = 2048
HOLD = 256
COLUMNS = (
    "questionId",
    "docId",
    "ucsf_document_id",
    "ucsf_document_page_no",
    "data_split",
    "question",
    "answers",
)
CODE = (
    "research/document_reading/projection.py",
    "equisymbol/scan_pixels.py",
    "research/document_reading/geometry.py",
    "research/document_reading/archives.py",
    "research/document_reading/training_words.py",
)


def binding(pin):
    if (
        not __debug__
        or sha(a.PUBLIC / "two-resolutions.md") != DESIGN
        or sha(a.PUBLIC / "geometry.json") != SUMMARY
        or pin != SUMMARY
    ):
        raise ValueError("Changed training plan or geo census")
    plans = read(a.PUBLIC / "geometry.json")
    if plans["archives"] != g.w.FILES or any(
        sha(Path(__file__).with_name(k)) != v for k, v in plans["code"].items()
    ):
        raise ValueError("Geometry evidence changed")
    return dict(
        design=DESIGN,
        summary=SUMMARY,
        index=a.SIGNATURE,
        files={p.name: h["sha256"] for p, _, h in a.entries("training")},
        code={k: sha(k) for k in CODE},
        ocr=g.w.FILES,
    )


def check(pin, which=DATA):
    if not __debug__ or not pin or sha(OUT) != pin:
        raise ValueError("Supply external training projection digest")
    m = read(OUT)
    if m["binding"] != binding(SUMMARY) or m["complete"] is not True:
        raise ValueError("Training records incomplete")
    for name in which:
        if name not in DATA or sha(FOLDER / name) != m["sha256"][name]:
            raise ValueError("Damaged projection")
    return m


def order():
    with gzip.open(FOLDER / "order.jsonl.gz", "rb") as rows:
        for n, s in enumerate(rows):
            record = json.loads(s)
            if record["index"] != n:
                raise ValueError("Damaged order")
            yield record


def detect_only(geometry):
    z = list(g.words(geometry))
    b = np.asarray([points for _, _, points in z], np.int32).reshape(-1, 4, 2)
    envelopes = np.concatenate((b.min(axis=1), b.max(axis=1)), axis=1)
    if (envelopes < 0).any() or (envelopes[:, 2:] > [geometry["width"], geometry["height"]]).any():
        raise ValueError("OCR geometry outside original image")
    valid = (envelopes[:, 2:] > envelopes[:, :2]).all(1)
    words = [v[1] for v, keep in zip(z, valid, strict=True) if keep]
    lines = np.asarray([v[0] for v in z], np.int32)
    return dict(
        size=(geometry["height"], geometry["width"]),
        rectangles=envelopes[valid],
        lines=lines[valid],
        words=words,
        degenerate=int((~valid).sum()),
    )


def transcripts():
    for page, item in g.records():
        if str(item["status"]).lower() != "succeeded":
            raise ValueError("Missing training geometry")
        yield page, detect_only(g.page(item))


def codewords(words):
    valid = np.asarray([1 <= len(w) <= px.CAP and " " not in w for w in words], dtype=bool)
    packed = b"".join(
        w.encode("ascii").ljust(px.CAP, b" ") for w, k in zip(words, valid, strict=True) if k
    )
    result = np.frombuffer(packed, dtype=np.uint8).reshape(-1, px.CAP) - 32
    if (result > len(px.ALPHABET)).any():
        raise ValueError("Invalid optical class")
    return valid, result


def open_shard(path, spec, columns=None):
    if not a.valid(path, spec):
        raise ValueError("Input archive digest mismatch: " + path.name)
    with pq.ParquetFile(path) as table:
        for part in table.iter_batches(batch_size=8, columns=columns, use_threads=False):
            yield from part.to_pylist()


def held(documents):
    keys = set(documents)
    return set(
        sorted(keys, key=lambda k: (sha256(("field/602990/" + k).encode("ascii")).digest(), k))[:HOLD]
    )


def agreed(x, y):
    return all(str(x[k]) == str(y[k]) for k in COLUMNS) and x["data_split"] == "train"


def training(sources=None):
    pages, roster = g.training_indices()
    used = set()
    images = {}
    for path, _, spec in a.entries("training") if sources is None else sources:
        for x in open_shard(path, spec):
            key = int(x["questionId"])
            if key in used or key not in roster or not agreed(x, roster[key]):
                raise ValueError("Training list discrepancy: " + path.name + " " + str(key))
            used.add(key)
            data = x["image"]["bytes"]
            if not data:
                raise ValueError("Missing original image")
            digest = sha256(data).hexdigest()
            doc = x["docId"]
            if doc in images:
                if images[doc] != digest:
                    raise ValueError("Repeated page has different bytes: " + str(doc))
                continue
            images[doc] = digest
            yield doc, x["ucsf_document_id"], data, digest
        print("documents", path.name, len(images), len(used), flush=True)
    if sources is None and (used != roster.keys() or len(images) != len(pages)):
        raise ValueError("Incomplete roster")


def field(ink, item):
    if tuple(item["size"]) != ink.shape:
        raise ValueError("Page dimensions disagree")
    b = item["rectangles"]
    boxes = np.zeros((UBOX, 4), dtype="<f4")
    if len(b) + 1 > UBOX:
        raise ValueError("Too many annotated words on one page")
    coords = b * px.factor(ink)
    owners = px.votes(coords)
    boxes[1 : len(coords) + 1] = coords / px.STEP
    valid, codes = codewords(item["words"])
    return (px.view(ink), owners, boxes, px.bands(ink, b[valid]), codes)


def condition(ledger):
    dev = held(row["document"] for row in ledger)
    excluded = {x["pixels"] for x in ledger if x["document"] in dev}
    for row in ledger:
        row["fold"] = (
            "diagnostic"
            if row["document"] in dev
            else "overlap"
            if row["pixels"] in excluded
            else "training"
        )
    return ledger


def describe(rows, question_counts):
    result = {}
    for k in ("training", "diagnostic", "overlap"):
        x = [i for i in rows if i["fold"] == k]
        result[k] = dict(
            pages=len(x),
            documents=len({i["document"] for i in x}),
            questions=sum(question_counts[i["page"]] for i in x),
            pictures=len({i["pixels"] for i in x}),
            **{
                key: sum(i[key] for i in x)
                for key in ("words", "degenerate", "labels", "eligible", "cells", "placed")
            },
        )
    return result


def save(records, targets):
    cursor = 0
    for i, (doc, original, raw, digest) in enumerate(records):
        t = targets.pop(doc)
        image = px.picture(raw)
        scaled, owners, boxes, fields, labels = field(image, t)
        yield (
            tuple((scaled, owners, boxes, fields, labels)),
            dict(
                index=i,
                page=doc,
                document=original,
                encoded=digest,
                pixels=px.fingerprint(image),
                size=list(image.shape),
                degenerate=t["degenerate"],
                words=len(t["words"]),
                start=cursor,
                labels=len(labels),
                eligible=int((labels > 0).sum()),
                cells=int((owners > 0).sum()),
                placed=int(len(np.unique(owners[owners != 0]))),
            ),
        )
        cursor += len(labels)
    if targets:
        raise ValueError("Unmatched archive annotations")


def run(pin):
    from research.glyph_law.inputs import bounds

    cg = bounds(5, False)
    os.umask(0o077)
    cv2.setNumThreads(1)
    started = perf_counter()
    tag = binding(pin)
    if OUT.exists() or FOLDER.exists():
        raise FileExistsError("Preserve previous files")
    if shutil.disk_usage(a.PRIVATE).free < 86 << 30:
        raise RuntimeError("Reserved space")
    if not all(s.exists() and s.stat().st_size == meta["size"] for s, _, meta in a.entries("training")):
        raise FileNotFoundError("All training images required")
    targets = dict(transcripts())
    questions = Counter(i["docId"] for i in g.w.source())
    if targets.keys() != questions.keys():
        raise ValueError("Missing page")
    print("project", len(targets), sum(questions.values()), flush=True)
    FOLDER.mkdir()
    rows = []
    with ExitStack() as context:
        handles = [context.enter_context((FOLDER / k).open("xb", buffering=1 << 20)) for k in DATA[:-1]]
        for arrays, meta in save(training(), targets):
            for f, arr in zip(handles, arrays, strict=True):
                f.write(memoryview(arr).cast("B") if arr.size else b"")
            rows.append(meta)
    condition(rows)
    with (FOLDER / DATA[-1]).open("xb") as out:
        with gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as f:
            for record in rows:
                f.write(json.dumps(record, separators=(",", ":")).encode() + b"\n")
    if list(order()) != rows:
        raise ArithmeticError("Receipt replay")
    n = len(rows)
    words = sum(x["labels"] for x in rows)
    counts = describe(rows, questions)
    if not (
        n == 10194
        and sum(x["words"] + x["degenerate"] for x in rows) == 1824105
        and len(questions) == n
        and sum(questions.values()) == 39463
        and counts["diagnostic"]["documents"] == HOLD
        and words == sum(i["labels"] for i in counts.values())
    ):
        raise ArithmeticError("Geometry vs recount")
    sizes = {s: (FOLDER / s).stat().st_size for s in DATA}
    expected = [n * px.SIDE**2, n * 2 * px.GRID**2, n * UBOX * 16, words * px.W * 32, words * px.CAP]
    if list(sizes.values())[:-1] != expected or sum(sizes.values()) > (30 << 30):
        raise ArithmeticError("Projection size")
    hashes = {k: sha(FOLDER / k) for k in DATA}
    summary = dict(
        format="two-view-document-training/1",
        binding=tag,
        cohort=counts,
        n_pages=n,
        n_crops=words,
        sha256=hashes,
        bytes=sizes,
        seconds=perf_counter() - started,
        complete=True,
        peak=int((cg / "memory.peak").read_text()),
        swap=int((cg / "memory.swap.peak").read_text()),
    )
    if summary["swap"]:
        raise RuntimeError("Swap")
    write(OUT, summary)
    print("terminal", sha(OUT), counts, summary["seconds"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
