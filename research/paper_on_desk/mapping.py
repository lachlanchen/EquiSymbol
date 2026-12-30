"""Scoring only. The reader never receives a PDF character map."""

from __future__ import annotations
import ctypes
from dataclasses import dataclass
from functools import lru_cache
import math
import unicodedata

from .study import c

GRID = 1024


def reduce_text(raw):
    return "".join(
        c for c in unicodedata.normalize("NFKC", raw).casefold() if c.isalnum()
    )


def projected(codepoints):
    """Map normalized characters to engine indices, expanding ligatures.

    Where normalization composes a base with additional code points, retain
    the first character's position. Nonlocal normalization without this
    representation is detectable and cannot earn credit.
    """
    source = "".join(codepoints)
    text = reduce_text(source)
    slots = []
    for i, s in enumerate(codepoints):
        if slots and unicodedata.combining(s):
            slots[-1][1] += s
        else:
            slots.append([i, s])
    items = [(c, i) for i, v in slots for c in reduce_text(v)]
    if text != "".join(k for k, i in items):
        # Map only unambiguous normalized positions with a unique origin.
        candidates = [(v, j) for j, t in enumerate(codepoints) for v in reduce_text(t)]
        if "".join(ch for ch, _ in candidates) != text:
            return text, [None] * len(text)
        items = candidates
    return text, [j for _, j in items]


@dataclass
class Plane:
    number: int
    normalized: str
    centers: list


def coordinates(page, width, height):
    import pypdfium2 as pdf

    table = page.get_textpage()
    try:
        chars = [
            chr(k) if 0 <= k <= 0x10FFFF else " "
            for k in (
                pdf.raw.FPDFText_GetUnicode(table, i)
                for i in range(table.count_chars())
            )
        ]
        normalized, indices = projected(chars)
        mx, my = width * GRID, height * GRID

        @lru_cache(maxsize=8)
        def read(i):
            if i is None:
                return
            try:
                x, y, r, b = table.get_charbox(i)
            except (ValueError, pdf.PdfiumError):
                return
            if not all(map(math.isfinite, (x, y, r, b))) or r <= x or b <= y:
                return
            u, v = ctypes.c_int(), ctypes.c_int()
            ok = pdf.raw.FPDF_PageToDevice(
                page,
                0,
                0,
                mx,
                my,
                0,
                (x + r) / 2,
                (y + b) / 2,
                ctypes.byref(u),
                ctypes.byref(v),
            )
            if ok and 0 <= u.value < mx and 0 <= v.value < my:
                return (u.value, v.value)

        return normalized, [read(i) for i in indices]
    finally:
        table.close()


def index(path, sheets):
    from equisymbol.document_eye.library import pdf

    with pdf(path.read_bytes()) as doc:
        assert len(doc) == len(sheets)
        for j, frame in enumerate(sheets):
            assert j + 1 == frame["page"]
            page = doc[j]
            try:
                yield Plane(j + 1, *coordinates(page, frame["width"], frame["height"]))
            finally:
                page.close()


def locate(value, planes):
    target = reduce_text(value)
    item = dict(phrase=c.digest(value), length=len(target))
    if len(target) < 20:
        return item | dict(status="short")
    first = None
    for plane in planes:
        j = plane.normalized.find(target)
        if j < 0:
            continue
        if first is not None or plane.normalized.find(target, j + 1) >= 0:
            return item | dict(status="ambiguous")
        first = plane, j
    if first is None:
        return item | dict(status="absent")
    plane, i = first
    points = [v for v in plane.centers[i : i + len(target)] if v is not None]
    status = "located" if 10 * len(points) >= 9 * len(target) else "coordinates"
    return item | dict(status=status, page=plane.number, start=i, points=points)


def supported(record, regions):
    if record["status"] != "located":
        return []
    positions = record["points"]
    found = []
    for v in regions:
        if v["page"] != record["page"] or v["error"] is not None:
            continue
        a, b, r, t = (k * GRID for k in v["rectangle"])
        same = sum(a <= x < r and b <= y < t for x, y in positions)
        if 2 * same >= len(positions):
            found.append(v["field"])
    return found
