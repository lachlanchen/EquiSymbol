"""Compose new input directly from native answer packets or exact glyph runs.

Only new text is rendered. Even if a packet has a spelling, use its actual
cells. A coordinate in the returned boundaries counts glyphs, never bytes.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio
from .day.workbook import Record
from .glyphs import Strip, _decode
from .immediate import LIMIT
from .visible_reply import Carrier

Fragment = Strip | Folio | Path | bytes | str


@dataclass(frozen=True, slots=True)
class Sheet:
    page: Strip
    boundaries: tuple[int, ...]

    def part(self, index: int) -> Strip:
        """Recover one original run, including any glyphs with unknown spelling."""
        if not 0 <= index < len(self.boundaries) - 1:
            raise IndexError(index)
        return self.page.select(*self.boundaries[index : index + 2])


def _ink(part: Fragment, remaining: int) -> Folio:
    if isinstance(part, str):
        if len(part) > remaining:
            raise ValueError("Too many marks in this page")
        return lexicon().alphabet.spelling.render(part.encode("utf-8")).strip_labels()
    if isinstance(part, Folio):
        return part.strip_labels()
    if isinstance(part, Path):
        if not part.is_file():
            raise ValueError("Expected a packet file")
        with part.open("rb") as f:
            part = f.read(LIMIT + 1)
    original = part if isinstance(part, Strip) else None
    if original is not None:
        part = original.eqg
    if (
        not isinstance(part, bytes)
        or not part.startswith(b"eqglyph\x01")
        or len(part) > LIMIT
    ):
        raise ValueError("Supply text, a strip, a folio or an EQG packet")
    restored = Carrier.receive(lexicon(), part)
    if restored.corrections or (original is not None and restored.ink != original.ink):
        raise ValueError("Supply an unmodified packet")
    return restored.ink


def compose(*parts: Fragment) -> Sheet:
    """Join 1–4096 cells in order with no implicit separators.

    Example: compose("A: ", first.answer, ". B: ", second.answer).
    Use .page as the input to Reader.ask or save .page.eqg for a later session.
    """
    if not 1 <= len(parts) <= 4096:
        raise ValueError("Supply one or more nonempty runs")
    cells = []
    edges = [0]
    pixels = 0
    for part in parts:
        run = _ink(part, 4096 - len(cells))
        if not len(run) or len(run) + len(cells) > 4096:
            raise ValueError("Each run must contain ink slots and the page must fit")
        pixels += sum(c.height * c.width for c in run.cells)
        if pixels > 32_000_000:
            raise ValueError("Page exceeds the packet pixel limit")
        cells.extend(run.cells)
        edges.append(len(cells))
    r = Record()
    meta = r.add("answer", Folio(tuple(cells)))
    page = Strip._unpack(meta, _decode(r.blobs))
    if page.ink.cells != tuple(cells):
        raise ArithmeticError("Joining changed the glyph sequence")
    if len(page.eqg) > LIMIT:
        raise ValueError("Supply a shorter page")
    return Sheet(page, tuple(edges))
