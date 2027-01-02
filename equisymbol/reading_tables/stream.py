"""Build a single, reversible table reading before the question is available."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from time import perf_counter

from radial.stream_folio import Glyph, Folio
from equisymbol.column_reading.scan import check, verify
from equisymbol.paired_stream import PairedStrip
from equisymbol.letter_parts import port
from equisymbol.pictured_reading.desk import picture
from equisymbol.studio_ink.typeset import typed, literal
from . import layout


@dataclass(frozen=True)
class Cell:
    text: str
    begin: int
    end: int

    @property
    def span(self):
        return (self.begin, self.end)


@dataclass(frozen=True)
class Table:
    doc: object
    rows: tuple[tuple[Cell, ...], ...]
    picture: dict | None
    trace: dict

    def get(self, row, column):
        return self.rows[row][column]

    @property
    def strings(self):
        return [[g.text for g in r] for r in self.rows]


def grid(text):
    """Ranges count marks. Structural tab and newline glyphs are never in an answer."""
    rows = []
    cursor = 0
    for line in text.split("\n"):
        cells = []
        for part in line.split("\t"):
            clean = part.strip(" ")
            i = cursor + len(part) - len(part.lstrip(" "))
            cells.append(Cell(clean, i, i + len(clean)))
            cursor += len(part) + 1
        rows.append(tuple(cells))
    if (
        not 1 <= len(rows) <= 64
        or not 2 <= len(rows[0]) <= 16
        or len(rows) * len(rows[0]) > 180
        or any(len(r) != len(rows[0]) for r in rows)
    ):
        raise ValueError(
            "Use a regular table. Paste rows separated by a newline, with tabs between cells."
        )
    if not any(c.text for r in rows for c in r):
        raise ValueError("The table is empty")
    return tuple(rows)


@lru_cache(maxsize=1)
def separators():
    pair = literal("\t\n.")
    return pair.reading.cells[:2]


def packet(seq, proposed=None):
    a = Folio(tuple(seq))
    return PairedStrip(a, Folio(tuple(proposed)) if proposed is not None else a)


def arrange(eye, image, adjust=None):
    """Read a contrast copy, then replace every raw letter with the exact coloured crop."""
    start = perf_counter()
    cuts = []
    actual = []
    reading = []
    found = layout.find(image)
    trim = 4 if "seams" in (found.column_hint, found.row_hint) else 0
    art = []
    blocks = []
    failed = []
    finish = perf_counter()
    for r, col, box in found.boxes():
        if r or col:
            divider = separators()[int(col == 0)]
            actual.append(divider)
            reading.append(divider)
            cuts.append(None)
        left, top, _, _ = box

        def mapped(piece):
            x, y, a, b = piece[:4]
            return [x + left, y + top, a + left, b + top]

        temp, regions = layout.unmixed(image.crop(box), trim)
        art.extend(mapped(area) for area in regions)
        offset = len(cuts)
        if temp.getextrema()[0] < 200:
            try:
                view = check(eye, temp.convert("RGBA"))
            except ValueError as e:
                # Do not silently treat an unreadable cell as a blank.
                raise ValueError(
                    f"Cannot verify the ink at row {r+1}, column {col+1}"
                ) from e
            seq = PairedStrip.loads(view.eqr)
            if "\t" in view.text or "\n" in view.text:
                raise ValueError("The print reader emitted a structural character")
            for patch, source in zip(
                seq.reading.cells, view.record["cuts"], strict=True
            ):
                rect = mapped(source)
                actual.append(Glyph.from_image(image.crop(rect)))
                reading.append(patch)
                cuts.append(rect)
            if len(cuts) == offset:
                failed.append([r, col])
        blocks.append(
            dict(row=r, column=col, box=list(box), begin=offset, end=len(cuts))
        )
    if failed:
        raise ValueError("No usable reading for a nonempty cell")
    original = packet(actual, reading)
    patched = original
    history = {}
    if adjust is not None:
        patched, history = adjust.apply(original)
        if patched.original != original.original:
            raise ValueError("Reinterpretation changed the observed marks")
    doc = port.show_pair(patched.eqr, "table", None)
    verify(image, doc, cuts)
    rows = grid(doc.text)
    for v in blocks:
        cell = rows[v["row"]][v["column"]]
        if not v["begin"] <= cell.begin <= cell.end <= v["end"]:
            raise ValueError("A proposed mark crossed a cell boundary")
    loc = dict(
        rgba=sha256(image.tobytes()).hexdigest(),
        size=list(image.size),
        cuts=cuts,
        regions=[],
        parts=[],
        source=port.stamp(doc.eqr),
    )
    trace = dict(
        columns=found.column_hint,
        rows=found.row_hint,
        blocks=blocks,
        colour_regions=art,
        changes=history,
        geometry_s=finish - start,
        total_s=perf_counter() - start,
    )
    return Table(doc, rows, loc, trace), original


def obtain(eye, page, adjust=None):
    im = picture(page)
    if im is not None:
        return arrange(eye, im, adjust)[0]
    text = typed(page)
    if text is not None:
        # Use the same physical control marks for a pasted TSV as the camera.
        clean = text.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
        if len(clean) > 4096:
            raise ValueError("Use at most 4096 glyphs")
        grid(clean)
        seq = literal(clean).eqr
        name = "typed"
    else:
        seq = port.Port(None, None, None).field(page).packet
        name = "reopened"
    doc = port.show_pair(seq, "table", None)
    return Table(doc, grid(doc.text), None, dict(source=name))


def question(eye, value):
    im = picture(value)
    if im is not None:
        return check(eye, im)
    text = typed(value)
    seq = (
        literal(text).eqr
        if text is not None
        else port.Port(None, None, None).field(value).packet
    )
    return port.show_pair(seq, "question", None)
