"""A common visual state for typed, tokenized, photographed and unnamed writing.

Only the ordered anonymous pictures cross a model boundary. Coordinates, source
transcriptions and token spans live on the caller's side of that boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import Protocol
from PIL import Image, ImageOps

from ..stream_folio import Folio, Glyph, LIMIT, png
from ..stream_ink_sheet import sheet
from ..stream_scroll import Address, EXTENT
from ..stream_scroll_input import Document, ranges
from .tokens import Pieces, vocabulary, partner_bytes, compatible, lexicon
from ..page_photograph import PageInput


@dataclass(frozen=True)
class Lens:
    """Exact text where a source coordinate or a unique authored bitmap supplies it."""

    cells: tuple[str | None, ...]

    @property
    def text(self):
        return None if None in self.cells else "".join(self.cells)

    @property
    def holes(self):
        return tuple(i for i, x in enumerate(self.cells) if x is None)

    def tokens(self, kind="native"):
        if kind not in ("native", "qwen"):
            raise ValueError("Choose native or qwen tokenization")
        if self.text is None:
            return None
        codec = vocabulary() if kind == "native" else partner_bytes()
        ids = codec.encode(self.text)
        decoded = (
            codec.decode(ids)
            if kind == "native"
            else b"".join(codec.words[i] for i in ids).decode("utf8")
        )
        if decoded != self.text:
            raise ArithmeticError("Noninvertible text projection")
        return ids


@dataclass(frozen=True)
class Printed:
    cells: Folio
    offsets: tuple[int, ...]


class Input(PageInput):
    """Read one object or a mixture. A PIL image is a page and a Glyph is one whole picture."""

    def __init__(self, press="shape"):
        if press not in ("shape", "trained"):
            raise ValueError("Choose shaped text or the training press")
        self.press = press
        super().__init__()

    @cached_property
    def symbols(self):
        return lexicon()

    @cached_property
    def shaper(self):
        if self.press == "shape":
            return super().shaper

        def trained(value):
            if not 0 < len(value) <= LIMIT:
                raise ValueError("Split long text before shaping")
            page = self.symbols.alphabet.spelling.render(value.encode("utf8")).strip_labels()
            if len(page) != len(value):
                raise ArithmeticError("Lost scalar position")
            return Printed(page, tuple(range(len(value) + 1)))

        return trained

    def stream(self, *parts):
        if not 1 <= len(parts) <= 256:
            raise ValueError("Use 1 to 256 parts")
        cells = []
        index = []
        text = []
        area = 0

        def add(visual, names, meta):
            nonlocal area
            area += sum(g.width * g.height for g in visual.cells)
            if not len(visual) or len(cells) + len(visual) > EXTENT or area > 256_000_000:
                raise ValueError("Expected nonempty parts, at most 262144 cells and 256 megapixels")
            index.append(
                dict(
                    meta,
                    original=original,
                    start=len(cells),
                    stop=len(cells) + len(visual),
                    visual=visual.fingerprint,
                )
            )
            cells.extend(visual.cells)
            text.extend(names)

        for original, x in enumerate(parts):
            x = compatible(x)
            if isinstance(x, Tape):
                for piece in x.doc.index:
                    i, j = piece["start"], piece["stop"]
                    add(Folio(x.cells[i:j]), x.doc.readings[i:j], piece)
            elif isinstance(x, (str, Pieces)):
                raw = x.text if isinstance(x, Pieces) else x
                if not 0 < len(raw) <= 2 << 20:
                    raise ValueError("Invalid text length")
                for left, right in ranges(raw):
                    shaped = self.shaper(raw[left:right])
                    offsets = tuple(i + left for i in shaped.offsets)
                    meta = dict(kind="text", offsets=offsets)
                    if isinstance(x, Pieces):
                        meta.update(
                            tokenizer=x.kind,
                            boundaries=x.boundary,
                            pieces=x.coordinates(offsets),
                            bytes_sha256=x.digest,
                        )
                    add(shaped.cells, [raw[i:j] for i, j in zip(offsets, offsets[1:])], meta)
            else:
                if isinstance(x, Image.Image):
                    if getattr(x, "n_frames", 1) != 1 or x.width * x.height > 32_000_000:
                        raise ValueError("Use a single image up to 32 megapixels")
                    x = png(ImageOps.exif_transpose(x).convert("RGBA"))
                if isinstance(x, bytes) and x.startswith((b"<", b"eqglyph\x01")):
                    x = self.unpack(x)
                visible, info = self.part(x)
                add(visible.strip_labels(), [None] * len(visible), info)
        return Tape(Document(tuple(cells), tuple(index), tuple(text)))


@dataclass(frozen=True)
class Tape:
    """A document and a detachable projection. .cells is the complete model-facing state."""

    doc: Document

    @property
    def cells(self):
        return self.doc.cells

    def __len__(self):
        return len(self.cells)

    @property
    def projection(self):
        return Lens(self.doc.readings)

    @property
    def visual(self):
        if len(self) > LIMIT:
            raise ValueError("Use .cells or .segments() for a long document")
        return Folio(self.cells)

    @cached_property
    def fingerprint(self):
        return self.doc.fingerprint

    def segments(self, limit=1024):
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= LIMIT:
            raise ValueError("Invalid chunk width")
        for i in range(0, len(self), limit):
            yield Folio(self.cells[i : i + limit])

    def blind(self):
        parts = []
        end = 0
        for part in self.segments():
            parts.append(dict(kind="stream", start=end, stop=end + len(part), visual=part.fingerprint))
            end += len(part)
        return Tape(Document(self.cells, tuple(parts), (None,) * len(self)))

    def replace(self, i, glyph):
        """Change exactly one cell. Invalidate the old transcription at this address."""
        if (
            isinstance(i, bool)
            or not isinstance(i, int)
            or not 0 <= i < len(self)
            or not isinstance(glyph, Glyph)
        ):
            raise ValueError("A replacement needs a valid address and one Glyph")
        cells = self.cells[:i] + (glyph.anonymous(),) + self.cells[i + 1 :]
        if sum(g.width * g.height for g in cells) > 256_000_000:
            raise ValueError("Edited stream exceeds the pixel limit")
        refs = []
        labels = list(self.doc.readings)
        for part in self.doc.index:
            a, b = part["start"], part["stop"]
            if not a <= i < b:
                refs.append(part)
                continue
            # Preserve untouched text and image coordinates. Never inherit the old scalar at i.
            for u, v in ((a, i), (i, i + 1), (i + 1, b)):
                if u == v:
                    continue
                if u == i:
                    meta = dict(kind="glyph", edited=True)
                    labels[i] = None
                else:
                    meta = dict(part)
                    for key in ("pieces", "boxes", "origins", "offsets"):
                        if key in meta:
                            meta[key] = part[key][u - a : v - a + int(key == "offsets")]
                refs.append(dict(meta, start=u, stop=v, visual=Folio(cells[u:v]).fingerprint))
        return Tape(Document(cells, tuple(refs), tuple(labels)))


@dataclass(frozen=True)
class Copy:
    """Protected coordinates plus two content checks. This contains no printed answer or transcript."""

    source: str
    packet: bytes
    expected: str

    def apply(self, tape: Tape):
        if tape.fingerprint != self.source:
            raise ValueError("This copy refers to a different page")
        address, errors = Address.receive(self.packet)
        pixels = address.cells(tape.cells)
        if pixels.fingerprint != self.expected:
            raise ValueError("Decoded address returns different pixels")
        # Repack the corrected word before applying the strict position verifier.
        from ..continuous_page import Selection

        readable = Selection(pixels, address.pack(), address.left, 0.0)
        return Reply(
            pixels,
            Lens(tape.doc.readings[address.left : address.right]),
            "edge",
            tuple(tape.doc.locate(readable)),
            replace(self, packet=readable.packet),
            tuple(map(int, errors)),
        )


@dataclass(frozen=True)
class Reply:
    visual: Folio
    projection: Lens
    stop: str
    origin: tuple
    copy: Copy | None = None
    corrections: tuple = ()
    score: float | None = None
    trace: object = None

    def __post_init__(self):
        if (
            self.visual.strip_labels() != self.visual
            or len(self.visual) != len(self.projection.cells)
            or len(self.origin) != len(self.visual)
        ):
            raise ValueError("Unaligned visual reply")

    def sheet(self):
        return sheet(self.visual)

    def png(self, columns=16):
        return self.visual.framed(columns=columns)


class Readout(Protocol):
    def select(self, question: Folio, source: tuple[Glyph, ...], mode: str): ...


class Pen(Protocol):
    def write(self, question: Folio, source: Folio | None, **options) -> Reply: ...


class Model:
    """Bind a page layer, a visual reader and an optional visual writer. Each accepts raw ink only."""

    def __init__(
        self, *, reader: Readout | None = None, pen: Pen | None = None, layer=None, edition="together"
    ):
        self.input = Input() if layer is None else layer
        self._reader = reader
        self._pen = pen
        self.edition = edition

    @classmethod
    def load(cls, file, pin, **options):
        """Use an exported student without importing the training system."""
        from .weights import load_reader

        return cls(reader=load_reader(file, pin), edition=pin, **options)

    @cached_property
    def reader(self):
        if self._reader is not None:
            return self._reader
        from ..continuous_page import Reader

        return Reader.load(self.edition)

    @cached_property
    def pen(self):
        if self._pen is not None:
            return self._pen
        from .writing import WholeInk

        return WholeInk()

    def stream(self, *parts):
        if len(parts) == 1 and isinstance(parts[0], Tape):
            return parts[0]
        return self.input.stream(*parts)

    def read(self, question, source, *, mode="aligned"):
        q = self.stream(question).visual
        original = self.stream(source)
        answer = self.reader.select(q, original.cells, mode=mode)
        copy = Copy(original.fingerprint, answer.packet, answer.visual.fingerprint)
        result = copy.apply(original)
        if answer.visual != result.visual or result.origin[0]["position"] != answer.left:
            raise ArithmeticError("Reader and protected receiver disagree")
        return replace(result, score=float(answer.score))

    def write(self, question, source=None, **options):
        inputs = {"question": self.stream(question)}
        if source is not None:
            inputs["source"] = self.stream(source)
        q = inputs["question"].visual
        p = None if source is None else inputs["source"].visual
        ans = self.pen.write(q, p, **options)
        # Attach a source label only after the writer has committed to its final pixels.
        labels = list(ans.projection.cells)
        for j, r in enumerate(ans.origin):
            if r.get("action") == "lift":
                doc = inputs[r["field"]]
                i = r["position"]
                if not 0 <= i < len(doc) or doc.cells[i] != ans.visual.cells[j]:
                    raise ValueError("A copied glyph has a different source")
                labels[j] = doc.doc.readings[i] if options.get("project", True) else None
        return replace(ans, projection=Lens(tuple(labels)))
