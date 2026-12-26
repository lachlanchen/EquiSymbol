"""Reversible spacing of anonymous glyphs on a vision reader's patch grid.

Only columns identical to opaque white in all four channels are omitted.
The layout witness needs no text, dictionary entries or patches of hidden ink.
"""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256

from PIL import Image, ImageChops
from radial.stream_folio import Folio, Glyph, PAPER, PIXELS, SIDE
from . import ink

PITCH = 32
MARGIN = PITCH // 2
LOW = 8
HIGH = 30
FLOOR = 64
MAX = 8192
FORMAT = "equigraph-spacing-1"


@dataclass(frozen=True, slots=True)
class Shape:
    start: int
    width: int
    rows: int
    narrow: bool
    hard: bool


def units(n):
    return (n + PITCH - 1) // PITCH


def _bounds(w, h, rgba):
    page = Image.frombytes("RGBA", (w, h), rgba)
    # getbbox() on RGBA can ignore all channels other than alpha.
    diff = ImageChops.difference(page, Image.new("RGBA", (w, h), PAPER))
    ranges = [b for band in diff.split() if (b := band.getbbox())]
    if not ranges:
        return 0, min(6, w), False
    start = min(b[0] for b in ranges)
    occupied = max(b[2] for b in ranges) - start
    return start, occupied, occupied <= 18


cached = lru_cache(maxsize=4096)(_bounds)


def shape(cell, close):
    w, h, raw = cell.width, cell.height, cell.rgba
    a, b, narrow = (cached if w * h <= 1024 else _bounds)(w, h, raw)
    line = (w, h) == (32, 32) and raw == ink.LINE.rgba
    return Shape(a if close else 0, b if close else w, units(h), narrow, line)


def layout(forms, cols, gap):
    """For each cut store optimum cost and the last line that attains it."""
    n = len(forms)
    width = (cols - 1) * PITCH
    costs = [(0, 0, 0)]
    parents = []
    for stop in range(1, n + 1):
        best = None
        end = forms[stop - 1]
        split = int(stop < n and not end.hard and end.narrow and forms[stop].narrow)
        penalty = stop < n and not end.hard
        span = -gap
        high = 0
        for k in range(stop - 1, -1, -1):
            mark = forms[k]
            if mark.hard and k + 1 < stop:
                break
            span += mark.width + gap
            if span > width:
                break
            high = max(high, mark.rows)
            height, count, slack = costs[k]
            score = (
                height + high,
                count + split,
                slack + ((width - span) ** 2 if penalty else 0),
            )
            if best is None or score < best:
                best = score
                cut = k
        if best is None:
            return None
        parents.append(cut)
        costs.append(best)

    high, breaks, roughness = costs[n]
    h = max(3, high + 1, (FLOOR + cols - 1) // cols)
    edges = []
    i = n
    while i:
        edges.append(i)
        i = parents[i - 1]
    # A lower potential at each prefix certifies the global height bound.
    return dict(
        columns=cols,
        rows=h,
        positions=cols * h,
        breaks=breaks,
        height=high,
        slack=roughness,
        ends=edges[::-1],
        potential=[u[0] for u in costs],
    )


def key(row):
    return (
        row["positions"],
        row["breaks"],
        row["height"],
        row["slack"],
        row["columns"],
    )


def display(folio, *, close=True):
    """Return the full-resolution RGBA proof and its JSON-ready geometry."""
    if (
        not isinstance(folio, Folio)
        or len(folio) > MAX
        or not isinstance(close, bool)
        or sum(c.width * c.height for c in folio.cells) > PIXELS
    ):
        raise ValueError("Supply a bounded glyph strip")
    forms = tuple(shape(g, close) for g in folio.cells)
    gap = 2 if close else 0
    room = 1 + units(max((s.width for s in forms), default=0))
    last = max(HIGH, room)
    if last * PITCH > SIDE:
        raise ValueError("Mark does not fit with page margins")
    options = [
        x
        for cols in range(max(LOW, room), last + 1)
        if (x := layout(forms, cols, gap)) is not None
        and x["rows"] * PITCH <= SIDE
        and x["positions"] * PITCH**2 <= PIXELS
    ]
    if not options:
        raise ValueError("Split the strip to retain full resolution")
    winner = min(options, key=key)
    size = (winner["columns"] * PITCH, winner["rows"] * PITCH)
    out = Image.new("RGBA", size, PAPER)
    cells = []
    i = 0
    y = MARGIN
    for stop in winner["ends"]:
        height = PITCH * max(form.rows for form in forms[i:stop])
        x = MARGIN
        for j in range(i, stop):
            cell = folio.cells[j]
            spec = forms[j]
            top = y + (height - cell.height) // 2
            a, w = spec.start, spec.width
            box = [x, top, x + w, top + cell.height]
            out.paste(cell.original().crop((a, 0, a + w, cell.height)), box)
            cells.append([*box, a, cell.width - a - w])
            x += w + gap
        y += height
        i = stop
    assert y == MARGIN + winner["height"] * PITCH
    return out, dict(
        format=FORMAT,
        close=close,
        shape=list(size),
        cells=cells,
        columns=winner["columns"],
        positions=winner["positions"],
        alternatives=options,
        source=folio.fingerprint,
        pixels=sha256(out.tobytes()).hexdigest(),
    )


def recover(page, cells):
    """Recover using only the page and six integers per rectangle."""
    if (
        not isinstance(page, Image.Image)
        or page.mode != "RGBA"
        or max(page.size) > SIDE
        or page.width * page.height > PIXELS
        or not isinstance(cells, (tuple, list))
        or len(cells) > MAX
    ):
        raise ValueError("Expected a bounded RGBA page and its cut list")
    area = 0
    result = []
    for row in cells:
        if (
            not isinstance(row, (list, tuple))
            or len(row) != 6
            or any(not isinstance(v, int) or isinstance(v, bool) for v in row)
        ):
            raise ValueError("Invalid rectangle")
        x, y, right, bottom, before, after = row
        width = before + right - x + after
        if not (
            0 <= x < right <= page.width
            and 0 <= y < bottom <= page.height
            and min(before, after) >= 0
            and width <= SIDE
        ):
            raise ValueError("Cut outside page")
        area += width * (bottom - y)
        if area > PIXELS:
            raise ValueError("Too many source pixels")
        g = Image.new("RGBA", (width, bottom - y), PAPER)
        g.paste(page.crop((x, y, right, bottom)), (before, 0))
        result.append(Glyph.from_image(g))
    return Folio(tuple(result))


def checked(page, record):
    """Demand the canonical full sheet, including its whitespace, and all bounds."""
    if not isinstance(record, dict) or record.get("format") != FORMAT:
        raise ValueError("Incompatible spacing record")
    run = recover(page, record.get("cells"))
    if (
        record.get("pixels") != sha256(page.tobytes()).hexdigest()
        or record.get("source") != run.fingerprint
    ):
        raise ValueError("Changed page or marks")
    original, geometry = display(run, close=record.get("close"))
    if geometry != record or original.tobytes() != page.tobytes():
        raise ValueError("Changed spacing record")
    return run
