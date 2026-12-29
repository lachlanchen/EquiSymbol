"""Register long printed columns without independently cropping page bands.

Top rows, rather than pixels, partition the search. Every crossing window lives
in the band containing its first row. The final phase and the disjoint row
cover are selected once, for the whole population of matches.
"""

from collections import defaultdict

import numpy as np
from PIL import Image

from . import print_grid as g

SIDE = g.SIDE
AREA = 16_000_000
LIMIT = 8192


def mask_for(page):
    if (
        not isinstance(page, Image.Image)
        or not 1 <= min(page.size) <= max(page.size) <= 8192
        or page.width * page.height > AREA
    ):
        raise ValueError("Use a page up to 16 megapixels, at most 8192 px per side")
    if "A" in page.getbands() or "transparency" in page.info:
        white = Image.new("RGBA", page.size, "white")
        white.alpha_composite(page.convert("RGBA"))
        page = white
    return np.ascontiguousarray(np.asarray(page.convert("L")) < 128, np.uint8)


def bands(mask, bank, *, max_pixels=8_000_000):
    """Recover exactly the original global coordinates, including across seams."""
    h, w = mask.shape
    if min(h, w) < SIDE:
        return np.empty((0, 3), np.int32)
    if not SIDE * w <= max_pixels <= 8_000_000:
        raise ValueError("Band budget does not hold a complete mark")
    rows = max_pixels // w - SIDE + 1
    seen = 0
    blocks = []
    for start in range(0, h - SIDE + 1, rows):
        chunk = mask[start : start + rows + SIDE - 1]
        matches = g.find(chunk, bank)
        if matches is None or len(matches) + seen > g.MAX_HITS:
            return None
        matches[:, 0] += start
        blocks.append(matches)
        seen += len(matches)
    return np.concatenate(blocks, axis=0)


def plan(grid, page):
    """Locate a continuous rectangular grid in a single global coordinate system."""
    mask = mask_for(page)
    totals = mask.sum(axis=1)
    active = int(totals.sum())

    def fail(reason, mass=0):
        return g.Location(reason, (), active, mass, (), None)

    if not active:
        return fail("blank")
    hits = bands(mask, grid.table)
    if hits is None:
        return fail("excess")
    weights = defaultdict(lambda: defaultdict(int))
    for y, x, index in hits.tolist():
        weights[x % SIDE][y] += grid.counts[index]
    # Find one maximum-weight non-overlapping row cover and one phase.
    cols = np.flatnonzero(mask.any(axis=0))
    lo, hi = int(cols[0]), int(cols[-1])
    best = layout = None
    for phase, scores in sorted(weights.items()):
        origin = lo - (lo - phase) % SIDE
        ncols = (hi - origin) // SIDE + 1
        if origin < 0 or origin + ncols * SIDE > page.width:
            continue
        candidate = g.lines(totals > 0, scores)
        if candidate is not None:
            if best is None or candidate.pixels > best.pixels:
                layout = origin, ncols
            best = g.better(best, candidate)
    if layout is None:
        return fail("incomplete")
    if best.tied:
        return fail("ambiguous", best.pixels)
    if best.pixels > active:
        raise ArithmeticError("Overlapping registration hits")
    if 5 * best.pixels < 4 * active:
        return fail("unsupported", best.pixels)
    left, count = layout
    last = best.tops[-1]
    final_col = int(np.flatnonzero(mask[last : last + SIDE].any(axis=0))[-1])
    nlast = (final_col - left) // SIDE + 1
    n = (len(best.tops) - 1) * count + nlast
    if not 1 <= n <= LIMIT:
        return fail("long", best.pixels)
    rects = tuple(
        (x, y, x + SIDE, y + SIDE)
        for y in best.tops
        for x in range(left, left + SIDE * (nlast if y == last else count), SIDE)
    )
    if (
        len(rects) != n
        or sum(int(mask[y:b, x:r].sum()) for x, y, r, b in rects) != active
    ):
        raise ArithmeticError("Registered rectangles did not partition visible ink")
    return g.Location("ready", rects, active, best.pixels, best.tops, left % SIDE)


class Column:
    """An adapter for the native quotation path only. The writer is unchanged."""

    def __init__(self, original):
        self.original = original
        self.base = original.base

    def field(self, page):
        from . import pigment, lens

        grid = self.original.grid
        # A 508-mark image contains at least 520,192 px. Ordinary photographs
        # without exact anchors retain the original small-page optical route.
        if page.width * page.height < (g.MAX_MARKS + 1) * SIDE * SIDE:
            return self.original.field(page)
        loc = plan(grid, page)
        if loc.status == "ready":
            return pigment.address(page, loc.boxes), loc.report()
        if loc.status == "long" or page.width * page.height > 8_000_000:
            raise ValueError(
                "Use a complete printed grid up to 8192 marks, or send the original glyph file"
            )
        # Avoid re-running the exact grid search for a proportional photo.
        return lens.read_page(
            self.base.room.reader, page, False, self.base.scanner
        ), loc.report()
