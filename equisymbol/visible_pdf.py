"""One physical page and its visibly printed glyphs.

The rectangle stream stores *original* crops. Names are proposals and can be
erased. A font can name a perfectly visible glyph incorrectly. For a scan
there may be no names at all. The page is available in either case.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import math
import re
import unicodedata

import numpy as np
from PIL import Image


def key(data):
    return sha256(data).hexdigest()


def pixels(im):
    f = BytesIO()
    im.save(f, format="PNG", compress_level=4)
    return f.getvalue()


@dataclass(frozen=True)
class Mark:
    box: tuple[int, int, int, int]
    reading: str | None
    changed: int
    line: int
    start: int
    end: int


@dataclass
class Page:
    image: Image.Image
    text: str
    marks: tuple[Mark, ...]
    counts: dict
    reason: str
    suppressed: str

    def png(self):
        return pixels(self.image)

    def stream(self):
        from radial.stream_folio import Folio, Glyph

        # No side channel for the proposed name. Every mark keeps its location.
        return Folio(
            tuple(
                Glyph.from_image(self.image.crop(m.box), box=m.box, line=m.line)
                for m in self.marks
            )
        )

    def details(self):
        return dict(
            size=list(self.image.size),
            rgb=key(self.image.tobytes()),
            suppressed=self.suppressed,
            status=self.reason,
            counts=self.counts,
            text=key(self.text.encode("utf8")),
            positions=len(self.marks),
        )

    def digits(self):
        """Index nonnegative decimal magnitudes without inferring units or signs."""
        from fractions import Fraction

        matches = {}
        marks = self.marks
        i = 0
        for m in re.finditer(
            r"(?<![\d.,])(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?![0-9]|[,.][0-9])",
            self.text,
        ):
            while i < len(marks) and marks[i].end <= m.start():
                i += 1
            j = i
            while j < len(marks) and marks[j].start < m.end():
                j += 1
            if i == j or marks[i].start != m.start() or marks[j - 1].end != m.end():
                continue
            if m.end() - m.start() > 48 or any(x.reading is None for x in marks[i:j]):
                continue
            boxes = [x.box for x in marks[i:j]]
            x, y, u, v = zip(*boxes)
            matches.setdefault(str(Fraction(m.group().replace(",", ""))), []).append(
                dict(
                    span=[i, j], box=[min(x), min(y), max(u), max(v)], digits=m.group()
                )
            )
        return matches


def _regular(char):
    if not (0 < char <= 0x10FFFF) or char in (0xFFFD, 0xFFFC):
        return None
    t = chr(char)
    if unicodedata.category(t)[0] == "C" or t.isspace():
        return None
    return t


def _page(p):
    img = p.get_pixmap(
        matrix=_matrix(),
        colorspace=__import__("pymupdf").csRGB,
        alpha=False,
        annots=False,
    )
    return Image.frombytes("RGB", (img.width, img.height), img.samples)


def _matrix():
    import pymupdf

    return pymupdf.Matrix(2, 2)


def render(doc, n=0):
    """Match read() without probing any PDF names."""
    if doc.needs_pass or n < 0 or n >= len(doc):
        raise ValueError("Provide an unlocked page number")
    p = doc[n]
    w, h = p.rect.width * 2, p.rect.height * 2
    if not (2 <= w <= 7900 and 2 <= h <= 7900 and w * h <= 11_500_000):
        raise ValueError("Use a smaller page")
    return _page(p)


def _line_groups(rows):
    lines = []
    for item in sorted(rows, key=lambda v: (v[0], v[1][0], v[1][2])):
        base, (_, y, _, v), _, _ = item
        if not lines or base - lines[-1][0][0] > max(
            1.0, 0.27 * min(v - y, lines[-1][0][1][3] - lines[-1][0][1][1])
        ):
            lines.append([])
        lines[-1].append(item)
    for row in lines:
        yield sorted(row, key=lambda v: (v[1][0], v[1][2], v[0]))


def _read_order(rows, counts):
    # Leave genuine gaps between words and larger ones between table columns.
    # Never copy the PDF's other text, including a hidden whitespace string.
    named = []
    seq = []
    pos = 0
    for line, row in enumerate(_line_groups(rows)):
        last = None
        for _, (x, y, u, v), char, hits in row:
            if last is None:
                sep = "\n" if line else ""
            else:
                gap = (x - last[0]) / min(last[1], v - y)
                sep = "   " if gap >= 0.85 else " " if gap >= 0.132 else ""
            term = char or "□"
            if pos + len(sep) + len(term) > 7900:
                counts["truncated"] = len(rows) - len(named)
                return "".join(seq), tuple(named)
            seq.extend((sep, term))
            pos += len(sep)
            named.append(Mark((x, y, u, v), char, hits, line, pos, pos + 1))
            pos += 1
            last = (u, v - y)
            counts["unknown" if char is None else "named"] += 1
    return "".join(seq), tuple(named)


def read(raw: bytes, n=0):
    """Open a private in-memory copy. Never save or overwrite a source PDF."""
    import pymupdf as fitz

    if not isinstance(raw, bytes) or not 8 <= len(raw) <= 64 << 20:
        raise ValueError("Supply a PDF up to 64 MiB")
    counts = Counter()
    hidden = ""
    with fitz.open(stream=raw, filetype="pdf") as doc:
        image = render(doc, n)
        w, h = image.size
        p = doc[n]

        def skip(reason):
            return Page(image, "", (), dict(counts), reason, hidden)

        if p.rotation != 0:
            return skip("rotated")
        try:
            spans = p.get_texttrace()
            counts["items"] = sum(len(s["chars"]) for s in spans)
            if not counts["items"]:
                return skip("no_text_paint")
            if counts["items"] > 24000:
                return skip("crowded")
            # Suppress PDF text only in the disposable copy. Reject the proposal
            # if text paint remains or the render dimensions change.
            p.add_redact_annot(p.rect, fill=False, cross_out=False)
            ok = p.apply_redactions(images=0, graphics=0, text=0)
            if not ok or any(
                s.get("type", 3) != 3 and s["chars"] for s in p.get_texttrace()
            ):
                return skip("suppression_incomplete")
            other = _page(p)
        except (ValueError, RuntimeError, fitz.mupdf.FzErrorBase, OverflowError):
            return skip("suppression_failed")
        if image.size != other.size:
            return skip("size_changed")
        hidden = key(other.tobytes())
    occupied = np.zeros((h, w), dtype=np.uint16)
    # Record all printable footprints once. Count overlapping hypotheses even
    # if one of their names can't be decoded. Repeated identical draw operations
    # at one place are a single hypothesis (fill and stroke, simulated bold).
    candidates = {}
    area = 0
    for span in spans:
        draw = span["type"] in (0, 1, 2) and span["opacity"] > 0
        horizontal = (
            abs(span["dir"][0] - 1) < 0.005
            and abs(span["dir"][1]) < 0.005
            and span["wmode"] == 0
        )
        for code, gid, origin, box in span["chars"]:
            if not draw:
                counts["unpainted"] += 1
                continue
            if not all(math.isfinite(f) for f in (*origin, *box)):
                return skip("geometry")
            x, y, r, b = (int(round(2 * f)) for f in box)
            x, y, u, v = max(0, x), max(0, y), min(w, r), min(h, b)
            if u <= x or v <= y:
                counts["empty_box"] += 1
                continue
            vertex = (x, y, u, v)
            signature = (vertex, code, gid, horizontal)
            if signature in candidates:
                counts["overprint"] += 1
                continue
            area += (u - x) * (v - y)
            if area > 24_000_000:
                return skip("crowded")
            candidates[signature] = origin[1] * 2
            occupied[y:v, x:u] += 1
    changed = np.zeros((h, w), dtype=bool)
    a = np.asarray(image)
    z = np.asarray(other)
    for ch in range(3):
        changed |= np.abs(a[:, :, ch].astype(np.int16) - z[:, :, ch]) >= 24
    counts["delta"] = int(changed.sum())
    counts["outside"] = int(np.sum(changed & (occupied == 0)))
    if counts["outside"] > max(2000, 0.18 * counts["delta"]):
        return skip("unexplained_changes")
    free = changed & (occupied == 1)
    rows = []
    for (vertex, code, gid, horizontal), base in candidates.items():
        x, y, u, v = vertex
        if not horizontal:
            counts["not_horizontal"] += 1
            continue
        # Ignore a narrow rim on large boxes to reduce neighbouring overhang.
        pad = int((u - x) >= 10)
        hits = int(np.sum(free[y:v, x + pad : u - pad]))
        if hits < 2:
            counts["unconfirmed"] += 1
            continue
        if code in (9, 10, 13, 32, 160) and gid > 0:
            counts["space_overlap"] += 1
            continue
        name = _regular(code) if gid > 0 else None
        rows.append((base, vertex, name, hits))
    text, marks = _read_order(rows, counts)
    return Page(
        image,
        text,
        marks,
        dict(counts),
        "observed" if text else "no_visible_names",
        hidden,
    )
