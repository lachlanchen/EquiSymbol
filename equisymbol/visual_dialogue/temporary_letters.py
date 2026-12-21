"""Use a pair of cyclic alphabets to point at a glyph in a sentence.

All letter scores enter by *name order*. A decision returns its physical cut.
No output letter is interpreted as the identity of an unfamiliar character.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from fractions import Fraction
from hashlib import sha256
from math import isfinite

import numpy as np
from PIL import Image, ImageChops

from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph, png

from . import ink, ink_slots as slots, reading

ALPHABET = "ABCDEFGHIJKL"
DETECTOR = "fae7e685deba39a0f8c2577dedf68d7c8df6e599cacd248eac9b318702118986"
METHODS = ("single", "cycle", "all")
RED = (181, 14, 33)


def budget(n, method):
    if (
        not isinstance(n, int)
        or isinstance(n, bool)
        or not 0 <= n <= len(ALPHABET)
        or method not in METHODS
    ):
        raise ValueError("Expected a legal alphabet and reading policy")
    return min(n, dict(single=1, cycle=2, all=n)[method])


@dataclass(frozen=True)
class Decision:
    method: str
    views: int
    numerator: tuple[int, ...]
    denominator: int

    @property
    def ties(self):
        best = max(self.numerator, default=None)
        return tuple(i for i, x in enumerate(self.numerator) if x == best)

    @property
    def winner(self):
        return self.ties[0] if self.numerator else None

    def scores(self):
        return tuple(float(Fraction(x, self.denominator)) for x in self.numerator)

    def record(self):
        return dict(
            method=self.method,
            views=self.views,
            scores=self.scores(),
            ties=self.ties,
            winner=self.winner,
            numerator=[str(x) for x in self.numerator],
            denominator=str(self.denominator),
        )


def integrate(rows, method="cycle"):
    """Apply the reading budget to a nested sequence of finite binary logits."""
    n = len(rows[0]) if len(rows) else 0
    m = budget(n, method)
    if not m:
        if len(rows):
            raise ValueError("An empty alphabet requires zero visual passes")
        return Decision(method, 0, (), 1)
    if not m <= len(rows) <= n or any(len(row) != n for row in rows[:m]):
        raise ValueError("Incomplete or inconsistent readings")
    raw = [[float(v) for v in row] for row in rows[:m]]
    if any(not isfinite(v) for row in raw for v in row):
        raise ValueError("Nonfinite letter score")
    # Float denominators divide the largest one. Avoid rounded ties in
    # subtractions, even when the fitted utilities are nearly equal.
    ratio = [[x.as_integer_ratio() for x in row] for row in raw]
    scale = max(d for row in ratio for _, d in row)
    z = [[x * (scale // d) for x, d in row] for row in ratio]
    if m == 1:
        values = z[0]
    elif method == "cycle":
        # At site i the second print uses letter i+1. Compare it to
        # the score of the *same letter*, previously at the next site.
        d = [b - a for a, b in zip(*z, strict=True)]
        total = sum(d)
        values = [0]
        for gap in d[1:]:
            values.append(values[-1] + total - n * gap)
        if values[-1] + total != n * d[0]:
            raise ArithmeticError("Broken score circulation")
        scale *= n
    else:
        values = [sum(row[(i + t) % n] for t, row in enumerate(z)) for i in range(n)]
        scale *= n
    return Decision(method, m, tuple(x - values[0] for x in values), scale)


def residual(rows):
    """Unfitted rotations, in letter order. Never used to select a winner."""
    n = len(rows)
    if not n > 2:
        return None
    v = integrate(rows, "cycle").scores()
    if len(v) != n:
        raise ValueError("Use all rotations")
    z = np.asarray(rows, dtype=np.float64)
    errors = []
    for t in range(2, n):
        e = z[t] - z[0] - np.roll(v, t) + v
        errors.append(e - e.mean())
    return float(np.square(errors).mean() ** 0.5)


@lru_cache(maxsize=len(ALPHABET))
def _paint(name):
    # Retain equal magnification for narrow and wide capitals.
    g = ink.letter(name).original().convert("RGB")
    mask = ImageChops.invert(g.convert("L"))
    bbox = mask.getbbox()
    if not bbox:
        raise ValueError("Empty address character")
    tight = mask.crop(bbox)
    w, h = tight.size
    scale = 46 / max(h, w)
    tight = tight.resize((round(scale * w), round(scale * h)), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (64, 64), RED)
    x, y = (64 - tight.width) // 2, (64 - tight.height) // 2
    tile.paste(ink.WHITE, (x, y, x + tight.width, y + tight.height), tight)
    return tile


def reserve(image, sites):
    """Reconstruct the common gap centres from surviving print only."""
    a = slots.foreground(slots.grey(image))
    redacted = image.convert("RGB")
    if len(sites) > len(ALPHABET):
        raise ValueError("Too many marks on the page")
    gaps = {}
    for s in sites:
        x, y, r, b = s.box
        u, v = s.line
        if not (0 <= x < r <= image.width and 0 <= u <= y < b <= v <= image.height):
            raise ValueError("Invalid page location")
        a[y:b, x:r] = 0
        redacted.paste(ink.WHITE, s.box)
    for j, s in enumerate(sites):
        x, y, r, b = s.box
        u, v = s.line
        active = np.flatnonzero(a[u:v].any(0))
        start = int(np.max(active[active < x], initial=-1)) + 1
        end = int(np.min(active[active >= r], initial=image.width))
        gaps.setdefault((u, v, start, end), []).append(j)
    boxes = [None] * len(sites)
    for (u, v, lhs, rhs), ids in gaps.items():
        row = np.flatnonzero(a[u:v].any(1))
        cy = u + int((row[0] + row[-1]) // 2) if len(row) else (u + v) // 2
        width = rhs - lhs
        for j, index in enumerate(ids):
            x = lhs + ((2 * j + 1) * width) // (2 * len(ids))
            radius = max(0, min(16, width // (2 * len(ids)) - 1, cy - u, v - 1 - cy))
            boxes[index] = (x - radius, cy - radius, x + radius + 1, cy + radius + 1)
    return redacted, tuple(boxes)


@dataclass(frozen=True)
class Page:
    original: Image.Image
    sites: tuple
    available: Folio
    background: Image.Image
    boxes: tuple

    @classmethod
    def read(cls, image, detector):
        return cls.from_sites(image, slots.locate(detector, image))

    @classmethod
    def from_sites(cls, image, sites):
        bg, boxes = reserve(image, sites)
        original = image.copy()
        return cls(original, tuple(sites), slots.glyphs(original, sites), bg, boxes)

    def print(self, shift):
        n = len(self.sites)
        if not isinstance(shift, int) or isinstance(shift, bool) or not 0 <= shift < n:
            raise ValueError("Out of range rotation")
        out = self.background.copy()
        for i, box in enumerate(self.boxes):
            name = ALPHABET[(i + shift) % n]
            side = box[2] - box[0]
            out.paste(_paint(name).resize((side, side), Image.Resampling.LANCZOS), box)
        return out

    def write(self, decision):
        """Read the visible address back before asking for a source rectangle."""
        if len(decision.numerator) != len(self.sites):
            raise ValueError("Wrong stationary alphabet")
        k = decision.winner
        joint = lexicon()
        if k is None:
            return None, Carrier.make(joint, Folio(()))
        letter = Carrier.make(joint, reading.spelled(ALPHABET[k]))
        back = Carrier.receive(joint, letter.payload)
        if back.corrections or len(back.characters) != 1:
            raise ArithmeticError("Damaged temporary letter")
        j = ALPHABET.index(back.characters[0])
        if j != k:
            raise ArithmeticError("Wrong address")
        reply = Carrier.make(joint, Folio((self.available.cells[j],)))
        check = Carrier.receive(joint, reply.payload)
        item = Glyph.from_image(self.original.crop(self.sites[j].box))
        if check.ink.cells != (item,) or check.corrections:
            raise ArithmeticError("Lost source pixels")
        return back, check


def surface_record(page, decision):
    letter, reply = page.write(decision)
    pic = png(reply.ink.cells[0].original()) if letter else None
    row = decision.record() | dict(
        stop="complete" if letter else "abstain",
        box=page.sites[decision.winner].box if letter else None,
        command=sha256(letter.payload).hexdigest() if letter else None,
        eqg=sha256(reply.payload).hexdigest(),
        opaque=bool(reply.unidentified),
        png=sha256(pic).hexdigest() if pic else None,
    )
    return row, letter, reply, pic
