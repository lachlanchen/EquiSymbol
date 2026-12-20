"""Independently compare the visual samples, address mapping and re-entered pixels.

Reads only the image column in the authenticated SROIE *training* release.
The application calls the line camera and the image processor but no answer model.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import struct
from threading import RLock
from time import perf_counter
from types import SimpleNamespace
import cv2
from PIL import Image, ImageOps
import torch

from equisymbol.reading import Reader
from equisymbol.visual_dialogue import (
    photograph as ph,
    reading,
    print_page,
    printed_question,
    prompt,
)
from radial.stream_folio import Glyph
from research.paired_fields import project, download
from research.visual_dialogue import common as c
from research.follow_ink.study import start

E = c.BASE / "reader-access"
R = Path("research/reader_access")
M = Path("equisymbol/visual_dialogue")


def train_images():
    import pyarrow.parquet as pq

    table = pq.ParquetFile(download.corpus("train"))
    index = 0
    small = False
    for batch in table.iter_batches(batch_size=4, columns=["image"], use_threads=False):
        for row in batch.to_pylist():
            raw = row["image"]["bytes"]
            with Image.open(BytesIO(raw)) as pic:
                w, h = pic.size
                large = w * h > 8000000 or max(w, h) > 8192
                if large or not small:
                    native = ImageOps.exif_transpose(pic).convert("RGB")
                    yield index, large, raw, native
                    if not large:
                        small = True
            index += 1
    if index != 626 or not small:
        raise ValueError("Wrong SROIE training source")


def boxes(source, size):
    """Exact rational outward lift, calculated from the declared rectangles."""
    w, h = source.size
    W, H = size
    for p in source.places:
        x, y, r, b = p.box
        u, v = x * W // w, y * H // h
        right, base = (r * W + w - 1) // w, (b * H + h - 1) // h
        while v < base:
            end = min(base, v + 32_000_000 // (right - u))
            yield u, v, right, end
            v = end


def replay_original(item, raw, full):
    linked = ph.linked(item)
    if linked is None or linked.view.field.selected or linked.view.original != raw:
        raise ValueError("Lost original camera bytes or border")
    reference = list(boxes(item.page, full.size))
    if reference != list(linked.view.boxes) or not reference:
        raise ValueError("Mismatched region addresses")
    contents = sha256()
    first = last = None
    for b, g in zip(reference, linked.view.marks(), strict=True):
        check = full.crop(b).convert("RGBA")
        if (g.width, g.height) != check.size or g.rgba != check.tobytes():
            raise ArithmeticError("Source mark changed")
        contents.update(struct.pack("<IIII", *b))
        contents.update(g.rgba)
        if first is None:
            first = g
        last = g
    for j, original in ((0, first), (len(reference) - 1, last)):
        region = linked.view.take(j, j + 1)
        restored = reading.restore(region.assets())
        if restored.glyphs.cells != (original,) or region.glyphs != restored.glyphs:
            raise ArithmeticError("Re-entry changed mark")
    prior = item.glyphs.cells[0]
    white = Glyph.from_image(Image.new("RGB", (prior.width, prior.height), "white"))
    edited = item.replace(0, white)
    if ph.linked(edited) is not None:
        raise ValueError("Edited item retained an obsolete original")
    return dict(
        source_marks=len(reference),
        source_sha=contents.hexdigest(),
        edited=True,
        roundtrips=2,
    )


def check(reader, index, raw, original, large, role):
    page = role == "page"
    limit = prompt.PAGE if page else prompt.ASK
    start = perf_counter()
    item = reader.ingest(raw, page=page)
    end = perf_counter()
    expected = prompt.Plane.prepare(reader.model.proc, original, limit)
    lean = prompt.Plane.prepare(reader.model.proc, item.picture(), limit)
    if lean.grid != expected.grid or not torch.equal(lean.values, expected.values):
        raise ArithmeticError("Input changed during source replay")
    extra = {}
    if large:
        extra = replay_original(item, raw, original)
    elif (
        ph.linked(item) is not None
        or item.picture().convert("RGB").tobytes() != original.tobytes()
    ):
        raise ValueError("Changed standard intake")
    return dict(
        i=index,
        role=role,
        source=c.digest(raw),
        size=original.size,
        large=large,
        measured=item.page.size,
        model_marks=len(item.glyphs),
        grid=lean.grid,
        n=lean.length,
        values=lean.values.numel(),
        projection=c.digest(lean.values.numpy().tobytes()),
        camera_s=end - start,
        **extra,
    )


def run():
    c.check(
        E / "resolution.md",
        "346f04e64221728a831d6b8b28f5a1bf7ea3085113e5e5adf7cac853e14e8520",
    )
    tick = start("source_inking", budget=4)
    dest = E / "resolution.json"
    if dest.exists():
        raise FileExistsError(dest)
    src = [
        E / "resolution.md",
        R / "resolution.py",
        "equisymbol/reading.py",
        "equisymbol/stream_room.py",
        "equisymbol/visual_trace.py",
        "research/paired_fields/download.py",
        "radial/stream_folio.py",
        *[
            M / (k + ".py")
            for k in (
                "intake",
                "sheet",
                "paper_view",
                "print_page",
                "printed_question",
                "prompt",
                "ink",
                "reading",
                "mark_range",
                "response",
                "photograph",
                "perception",
                "layout",
            )
        ],
    ]
    pins = c.pins(src)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    model = SimpleNamespace(lock=RLock(), proc=project.base.processor(), detector=None)
    reader = Reader(model, camera=print_page.Camera(eye=printed_question.Eye()))
    ledger = []
    for i, large, raw, original in train_images():
        for role in ("page", "question"):
            ledger.append(check(reader, i, raw, original, large, role))
        if len(ledger) % 20 == 0:
            print(i, len(ledger), c.cost(tick)["wall_s"], flush=True)
    counts = Counter()
    modes = {}
    for k in ("page", "question"):
        rows = [r for r in ledger if r["large"] and r["role"] == k]
        modes[k] = dict(
            n=len(rows),
            multiple=sum(r["source_marks"] > 1 for r in rows),
            **{
                m: sum(r[m] for r in rows)
                for m in (
                    "source_marks",
                    "model_marks",
                    "roundtrips",
                    "camera_s",
                    "values",
                )
            },
        )
    for r in ledger:
        counts["cases"] += 1
        counts["large"] += r["large"]
        counts["values"] += r["values"]
        counts["positions"] += r["n"]
        counts["source_marks"] += r.get("source_marks", 0)
    if counts["large"] != 168 or len(ledger) != 170:
        raise ArithmeticError("Expected all detected large scans plus one control")
    c.verify(pins)
    done = dict(
        training=download.PINS["train"],
        counts=counts,
        by_role=modes,
        files=c.rows(E / "resolution.jsonl.gz", ledger),
        passed=True,
        cost=c.cost(tick),
        bindings=pins,
    )
    c.save(dest, done)
    print("sealed", c.sha(dest), counts, flush=True)


if __name__ == "__main__":
    run()
