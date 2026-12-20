"""A temporary visual alphabet cut from a numbered reference page.

Actions choose rectangles. Identity, spelling and provenance stay separate.
A reference can include a drawing with no character code or an entire strip.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import json
import re

from PIL import Image, ImageChops, ImageDraw
import numpy as np

from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph
from radial.stream_shelf import Shelf, normalized
from . import ink

BASE = Path(__file__).resolve().parents[2]
MANIFEST = BASE / "evidence/stream-v1/shelf/fit.json"
DIGEST = "22a5682db9ddd5c8e86d032b3d81c2679824e544545487446a95f1aec6c08cb6"
CATALOGUE = BASE / ".local/stream-v1/shelf/fit.db"
TILES = BASE / ".local/stream-v1/heritage/fit.bits"

STAGES = {
    "oracle": "Oracle bone 甲骨文",
    "bronze": "Bronze 金文",
    "spring_autumn": "Spring and Autumn 春秋",
    "warring_states": "Warring States 战国",
    "seal": "Seal script 篆文",
    "clerical": "Clerical script 隶书",
}
CHINESE = (
    "Mandarin",
    "original meaning",
    "analysis",
    "glyph origin",
    "definition",
    "說文",
    "經文",
    "formation",
    "hint",
    "decomposition",
    "Cantonese",
    "radical",
    "strokes",
    "components",
    "段注",
    "notes",
    "root gloss",
    "構形",
    "聲符",
    "simplified",
    "traditional",
    "parts",
    "meaning",
    "sense",
)
ENGLISH = (
    "entry",
    "origin",
    "meaning",
    "type",
    "examples",
    "language",
    "root form",
    "root",
    "root gloss",
    "ancestor",
    "parts",
    "source language",
    "source form",
    "base",
    "prefix",
    "suffix",
    "formation",
    "sense",
    "definition",
    "paragraph",
)
MAX_COUNT = 9
MAX_BODY = 160
WIDTH = 680
DISTINCT = ("clear", "rotate", "blind")


def library():
    raw = MANIFEST.read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected reference edition")
    info = json.loads(raw)
    return Shelf(CATALOGUE, sha256=info["index"], tiles=TILES, tile_hash=info["tiles"])


def han(s):
    return len(s) == 1 and bool(
        re.fullmatch("[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af]", s)
    )


def rank(text):
    return sha256(("visual-library/1200360/" + text).encode()).hexdigest()


def strip(text, width=WIDTH):
    """Print the complete field and remove only surrounding white space."""
    img = ink.compose(ink.typeset(text), width)
    box = ImageChops.difference(img, Image.new("RGB", img.size, "white")).getbbox()
    if not box:
        raise ValueError("No visible glyph")
    return img.crop(box)


def facts(page):
    # One complete, non-truncated piece per field. Keep the source occurrence.
    seen = set()
    for section in page.sections:
        for key, v in section["facts"].items():
            if key in seen or key in section["abridged"] or not 1 <= len(v) <= MAX_BODY:
                continue
            if "\ufffd" in v or "???" in v or not v.strip():
                continue
            seen.add(key)
            yield key, (v, section)


def pictures(page):
    return [p for p in page.pictures if p["c"] == page.head and p["stage"] in STAGES]


@dataclass(frozen=True)
class Slot:
    field: str
    label: str
    ink: Glyph
    # No label, reading, position or metadata on the emitted glyph.
    addresses: tuple[dict, ...]
    reading: str | None = None

    def __post_init__(self):
        if self.ink != self.ink.anonymous() or not self.label.strip():
            raise ValueError("Expected a labelled row and anonymous ink")

    def record(self):
        return dict(
            field=self.field,
            label=self.label,
            digest=self.ink.digest,
            addresses=self.addresses,
            reading=self.reading,
        )


def distinct(items):
    pool = {}
    for slot in items:
        k = slot.ink.digest
        old = pool.get(k)
        if old is None:
            pool[k] = slot
        else:
            if slot.ink != old.ink:
                raise ValueError("Picture collision")
            pool[k] = replace(
                old,
                label=old.label + " / " + slot.label,
                addresses=old.addresses + slot.addresses,
            )
    return tuple(pool.values())


@dataclass(frozen=True)
class Table:
    title: str
    rows: tuple[Slot, ...]

    def __post_init__(self):
        keys = [row.ink.digest for row in self.rows]
        if (
            not self.title.strip()
            or not 1 <= len(keys) <= MAX_COUNT
            or len(set(keys)) != len(keys)
        ):
            raise ValueError("A page has one to nine distinct visible entries")

    def rotated(self):
        return Table(self.title, self.rows[1:] + self.rows[:1])

    def render(self, *, labels=True):
        """Number and label columns never alter the payload rectangle."""
        w = 1192
        header = strip(self.title, 992)
        number = [strip(str(j + 1)) for j in range(len(self.rows))]
        captions = [strip(row.label, 380) for row in self.rows]
        heights = [
            max(72, g.height + 24, row.ink.height + 24)
            for row, g in zip(self.rows, captions, strict=True)
        ]
        top = header.height + 40
        h = top + sum(heights) + 8
        if h > 4096 or any(row.ink.width > w - 492 for row in self.rows):
            raise ValueError("Use more compact fields")
        image = Image.new("RGB", (w, h), "white")
        pen = ImageDraw.Draw(image)
        image.paste(header, (28, 16))
        pen.line((12, top - 2, w - 12, top - 2), fill="black", width=2)
        boxes = []
        for row, num, cap, height in zip(
            self.rows, number, captions, heights, strict=True
        ):
            mid = top + height // 2
            image.paste(num, (24, mid - num.height // 2))
            if labels:
                image.paste(cap, (76, mid - cap.height // 2))
            g = row.ink
            if g.original().getchannel("A").getextrema() != (255, 255):
                raise ValueError("A printed original must be opaque")
            left = 484
            y = mid - g.height // 2
            box = (left, y, left + g.width, y + g.height)
            image.paste(g.original().convert("RGB"), box)
            boxes.append(box)
            top += height
            pen.line((12, top - 1, w - 12, top - 1), fill="#cccccc", width=1)
        return image, tuple(boxes)

    def receive(self, glyph):
        if glyph is None:
            return 0
        for j, r in enumerate(self.rows, 1):
            if glyph == r.ink:
                return j
        raise ValueError("This mark does not appear on the page")

    def select(self, scores):
        """Choose the stop or one original, before recovering the feedback ID."""
        values = np.asarray(scores)
        if (
            values.ndim != 1
            or len(values) != len(self.rows) + 1
            or not np.isfinite(values).all()
        ):
            raise ValueError("Expected one finite score per physical choice and stop")
        i = int(np.argmax(values))
        return None if not i else self.rows[i - 1].ink

    def records(self):
        return [r.record() for r in self.rows]

    def transmit(self, marks):
        packet = Carrier.make(lexicon(), Folio(tuple(marks)))
        recovered = tuple(self.receive(g) for g in packet.ink.cells)
        return packet, recovered


def table(book, page):
    slots = []
    for item in pictures(page):
        glyph = Glyph.from_image(ink.photo(book.picture(item)))
        k = item["stage"]
        slots.append(Slot(k, STAGES[k], glyph, (dict(field=k, **item),)))
    values = dict(facts(page))
    priority = CHINESE if han(page.head) else ENGLISH
    ordered = list(dict.fromkeys([*priority, *values]))
    omitted = []
    for k in ordered:
        if len(slots) >= MAX_COUNT or k not in values:
            continue
        v, section = values[k]
        label = k[:1].upper() + k[1:]
        if not ink.supported(v) or not ink.supported(label):
            omitted.append(k)
            continue
        try:
            glyph = Glyph.from_image(strip(v))
        except ValueError:
            omitted.append(k)
            continue
        ref = dict(
            field=k,
            source=section["source"],
            title=section["title"],
            location=section["location"],
            head=section["head"],
            id=section["id"],
        )
        slots.append(Slot(k, label, glyph, (ref,), v))
    unique = distinct(slots)
    order = sorted(
        unique, key=lambda q: rank("slot/" + normalized(page.head) + "/" + q.field)
    )
    return Table(page.head, tuple(order)), omitted
