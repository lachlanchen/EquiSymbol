"""Lossless references to photo glyphs and restartable output blocks."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import math
import struct
import os
from time import perf_counter
import numpy as np
from PIL import Image

from hashlib import sha256
from . import study as s
from .study import c

METHOD = "394c1f402eea2abda1cbd25ccbf0827b2104add7c6917547d595cbf9644c71b2"
BLOCK = 64
MAX_PIXELS = 32_000_000
STEM = ("ordinal", "id", "rgb", "size")


def bind(method, *more):
    if method != METHOD:
        raise ValueError("Different comparison")
    c.check(s.A / "method.md", method)
    return s.bind(
        s.A / "method.md",
        s.R / "frame.py",
        "radial/stream_folio.py",
        "equisymbol/visible_reply.py",
        *more,
    )


def plane(pic):
    if pic.width * pic.height <= MAX_PIXELS:
        return pic
    rate = math.sqrt(MAX_PIXELS / (pic.width * pic.height))
    size = tuple(max(1, math.floor(v * rate)) for v in pic.size)
    return pic.resize(size, Image.Resampling.LANCZOS)


def expand(value, old, size):
    a, b, x, y = map(int, value)
    w, h = old
    if not (0 <= a < x <= w and 0 <= b < y <= h):
        raise ValueError("Invalid crop")
    u, v = size
    return [a * u // w, b * v // h, (x * u + w - 1) // w, (y * v + h - 1) // h]


class Prints:
    def __init__(self, photo):
        self.photo = photo
        self.page = plane(photo)
        self.raw = {}

    def take(self, box):
        raw = expand(box, self.page.size, self.photo.size)
        b = tuple(raw)
        if b not in self.raw:
            # The visible address itself can also describe a very large crop.
            # Hash rows in bounded strips with exactly Glyph.digest framing.
            a, top, x, y = b
            h = sha256(struct.pack("<II", x - a, y - top))
            for y0 in range(top, y, 512):
                h.update(
                    self.photo.crop((a, y0, x, min(y0 + 512, y)))
                    .convert("RGBA")
                    .tobytes()
                )
            self.raw[b] = h.hexdigest()
        return dict(box=raw, glyph=self.raw[b])

    def choices(self, boxes, scores):
        picks = {}
        for name, val in scores.items():
            if len(val) != len(boxes) or not np.isfinite(val).all():
                raise ValueError("Expected one score per candidate")
            j = int(np.argmax(val))
            picks[name] = dict(choice=j, **self.take(boxes[j]))
        return picks


def record(src):
    return {k: src[k] for k in STEM}


def aligned(src, out):
    if record(src) != record(out):
        raise ValueError("Unrelated question")


def check(path, first, last, pin, files):
    part = c.read(path)
    if (part["address"], part["first"], part["end"]) != (pin, first, last):
        raise ValueError("Mismatched block")
    if set(part["files"]) != set(files):
        raise ValueError("Incomplete block")
    for k, v in part["files"].items():
        c.check(path.parent / k, v)
    return part


def names(first, pixels=False):
    base = f"part-{first:05d}"
    return [base + ".jsonl.gz"] + ([base + ".zip"] if pixels else [])


def chunks(where, rows, bindings, action, *, pixels=False):
    where = Path(where)
    where.mkdir(parents=True, exist_ok=True)
    pin = c.digest(c.orjson.dumps(bindings, option=c.orjson.OPT_SORT_KEYS))
    pieces = []
    reused = []
    start = perf_counter()
    for i in range(0, len(rows), BLOCK):
        k = min(i + BLOCK, len(rows))
        files = names(i, pixels)
        mark = where / f"part-{i:05d}.json"
        if mark.exists():
            reused.append(i)
        else:
            with TemporaryDirectory(dir=where) as tmp:
                sub = Path(tmp)

                def data(z):
                    seen = set()
                    for j in range(i, k):
                        row = action(j, z, seen)
                        aligned(rows[j], row)
                        yield row

                if pixels:
                    with ZipFile(sub / files[1], "x") as z:
                        c.rows(sub / files[0], data(z))
                else:
                    c.rows(sub / files[0], data(None))
                pins = {key: c.sha(sub / key) for key in files}
                for name in files:
                    if (where / name).exists():
                        c.check(where / name, pins[name])
                    else:
                        os.link(sub / name, where / name)
                c.save(mark, dict(first=i, end=k, address=pin, files=pins))
        pieces.append(check(mark, i, k, pin, files))
        print(where.name, k, len(rows), round(perf_counter() - start, 2), flush=True)
    return dict(address=pin, recovered=reused, parts=pieces, questions=len(rows))


def groups(where, sources, doc, *, pixels=False):
    cursor = 0
    if len(sources) != doc["questions"] or doc["address"] != c.digest(
        c.orjson.dumps(doc["bindings"], option=c.orjson.OPT_SORT_KEYS)
    ):
        raise ValueError("Changed cohort")
    for part in doc["parts"]:
        i = cursor
        k = min(i + BLOCK, len(sources))
        files = names(i, pixels)
        if not i < k or part != check(
            where / f"part-{i:05d}.json", i, k, doc["address"], files
        ):
            raise ValueError("Damaged result")
        data = list(c.consume(where / files[0], part["files"][files[0]]))
        for src, out in zip(sources[i:k], data, strict=True):
            aligned(src, out)
        yield data, where / files[1] if pixels else None
        cursor = k
    if cursor != len(sources):
        raise ValueError("Truncated result")


def items(where, rows, doc, pixels=False):
    for data, _ in groups(where, rows, doc, pixels=pixels):
        yield from data


def timing(where, rows, doc, pixels=False):
    ns = Counter()
    for r in items(where, rows, doc, pixels=pixels):
        ns.update(r["ns"])
    return {k: v * 1e-9 for k, v in ns.items()}
