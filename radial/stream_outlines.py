"""Sparse visible spellings for historical scripts, with an exact inverse where it exists.

A cell is always carried in full. Hash prefixes accelerate lookup and never
decide equality. Replacing a *typed* scalar by ink is reversible in the
default mode. Pure display permits homographs with no chosen transcription.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont, features

from .stream_folio import Glyph, Folio

SIDE = 64
EM = 52
FORMAT = "equisymbol/isolated-ink/1"
PREFIX = Path("/usr/share/fonts")
# On disk, 13 bytes per scalar. Row number is also the secondary sort key.
ITEM = np.dtype([("cp", "<u4"), ("font", "u1"), ("stamp", "<u8")])


def file_digest(path):
    h = sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(2**18), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(blob):
    return int.from_bytes(sha256(blob).digest()[:8], "little")


def engine():
    return {"pillow": Image.__version__, "freetype": features.version("freetype2")}


def open_font(path, index):
    return ImageFont.truetype(str(path), EM, index=index, layout_engine=ImageFont.Layout.BASIC)


def paint(face, ch):
    # Use a single ink rectangle, including any disjoint parts. A glyph
    # wider than the nominal em is reduced with its aspect ratio intact.
    mask = face.getmask(ch, "L")
    if not mask.getbbox():
        return None
    a = Image.frombytes("L", mask.size, bytes(mask))
    mark = a.crop(a.getbbox())
    mark.thumbnail((SIDE - 4, SIDE - 4), Image.Resampling.LANCZOS)
    img = Image.new("L", (SIDE, SIDE), 255)
    img.paste(
        0,
        (
            (SIDE - mark.width) // 2,
            (SIDE - mark.height) // 2,
            (SIDE - mark.width) // 2 + mark.width,
            (SIDE - mark.height) // 2 + mark.height,
        ),
        mark,
    )
    return Glyph.from_image(img, method="outline")


@dataclass(frozen=True)
class Projection:
    original: Folio
    reading: Folio
    # (position, set of exact readings) in the original image only
    hits: tuple[tuple[int, tuple[str, ...]], ...]

    @property
    def ambiguous(self):
        return tuple((i, v) for i, v in self.hits if len(v) > 1)


class Impressions:
    """A model-independent lens onto the same Folio and address coder."""

    def __init__(self, rows, fonts):
        if (
            rows.dtype != ITEM
            or rows.ndim != 1
            or not len(rows)
            or not np.all(rows["cp"][1:] > rows["cp"][:-1])
            or rows["font"].max() >= len(fonts)
        ):
            raise ValueError("Corrupt outline index")
        self.rows = rows
        self.fonts = fonts
        self.order = rows["stamp"].argsort(kind="stable").astype(np.uint32)
        self.by_hash = rows["stamp"][self.order]
        self.codepoints = rows["cp"].copy()
        self.glyph = lru_cache(maxsize=384)(self._draw)

    @classmethod
    def load(cls, file, expected, *, fonts=PREFIX):
        p = Path(file)
        if not expected or file_digest(p) != expected:
            raise ValueError("Unverified outline manifest")
        h = json.loads(p.read_bytes())
        raw = p.with_name("outline.idx").read_bytes()
        if (
            h["format"] != FORMAT
            or h["engine"] != engine()
            or h["code"] != file_digest(__file__)
            or h["bytes"] != len(raw)
            or sha256(raw).hexdigest() != h["digest"]
            or len(raw) % ITEM.itemsize
        ):
            raise ValueError("Outline data, runtime or renderer mismatch")
        fonts = Path(fonts).resolve()
        handles = []
        for cfg in h["faces"]:
            path = (fonts / cfg["path"]).resolve()
            if not path.is_relative_to(fonts) or file_digest(path) != cfg["sha"]:
                raise ValueError("Different font file")
            handles.append(open_font(path, cfg["face"]))
        return cls(np.frombuffer(raw, ITEM), handles)

    def _draw(self, i):
        row = self.rows[i]
        out = paint(self.fonts[int(row["font"])], chr(int(row["cp"])))
        if out is None or fingerprint(out.rgba) != int(row["stamp"]):
            raise ValueError("A font produced different ink")
        return out

    def isolated(self, ch):
        u = ord(ch)
        i = self.codepoints.searchsorted(np.uint32(u)).item()
        if i == len(self.rows) or self.codepoints[i] != u:
            return None
        return self.glyph(i)

    def matches(self, cell):
        if cell.width != SIDE or cell.height != SIDE:
            return ()
        key = np.uint64(fingerprint(cell.rgba))
        i = self.by_hash.searchsorted(key).item()
        out = []
        while i < len(self.order) and self.by_hash[i] == key:
            j = int(self.order[i])
            if self.glyph(j).rgba == cell.rgba:
                out.append(chr(int(self.codepoints[j])))
            i += 1
        return tuple(out)

    def display(self, joint, source, *, pure=False, all_letters=False):
        """Expand unrepresented scalar escapes and carry all other pixels intact.

        Labels never select a cell. A scalar with no visible outline keeps
        its reversible spelling, even with pure=True.
        """
        out = []
        for original in source.cells:
            c = joint.known(original)
            if c is not None and (all_letters or c not in joint.alphabet.spelling.tiles.table):
                printed = self.isolated(c)
                if printed is not None and (pure or self.matches(printed) == (c,)):
                    out.append(replace(printed, line=original.line))
                    continue
            out.append(original)
        return Folio(tuple(out))

    def typed(self, joint, text, *, pure=False, all_letters=False):
        cells = Folio.typed(text, joint.alphabet.spelling.tiles)
        return self.display(joint, cells, pure=pure, all_letters=all_letters)

    def project(self, joint, source):
        """Infer exact scalar spellings from ink, separately from the original.

        Aliases keep local raster addresses. Never trust a text annotation
        attached to a drawing. The original is the authoritative reply.
        """
        converted = []
        hits = []
        for i, cell in enumerate(source.cells):
            matches = self.matches(cell)
            if matches:
                hits.append((i, matches))
            if len(matches) == 1:
                c = matches[0]
                converted.append(replace(joint.alphabet.spelling.cell(c), line=cell.line))
            else:
                converted.append(replace(cell, text=joint.known(cell), suggested=None, confidence=None))
        return Projection(source, Folio(tuple(converted)), tuple(hits))
