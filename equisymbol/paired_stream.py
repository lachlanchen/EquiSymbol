"""Two synchronized streams of ink. No text, weights or answer in the container."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from struct import Struct

from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio
from .visible_reply import Carrier

MAGIC = b"eqread01"
HEADER = Struct(">8sII")
LIMIT = 16 << 20
CHECKSUM = 32


def pack(original: bytes, reading: bytes) -> bytes:
    """Frame two streams. Full cell checks are mandatory on input."""
    if (
        not original
        or not reading
        or len(original) + len(reading) + HEADER.size + CHECKSUM > LIMIT
    ):
        raise ValueError("Two nonempty streams up to 16 MiB together")
    body = HEADER.pack(MAGIC, len(original), len(reading)) + original + reading
    return body + sha256(body).digest()


def parts(data: bytes):
    if not isinstance(data, bytes) or not HEADER.size + CHECKSUM < len(data) <= LIMIT:
        raise ValueError("Expected a paired reading up to 16 MiB")
    tag, n, m = HEADER.unpack_from(data)
    if tag != MAGIC or min(n, m) < 1 or HEADER.size + n + m + CHECKSUM != len(data):
        raise ValueError("Invalid paired reading lengths")
    if sha256(memoryview(data)[:-CHECKSUM]).digest() != data[-CHECKSUM:]:
        raise ValueError("Changed paired reading")
    edge = HEADER.size + n
    return data[HEADER.size : edge], data[edge:-CHECKSUM]


@dataclass(frozen=True, slots=True)
class PairedStrip:
    """One raw mark and one proposed mark for each address. Both are visual."""

    original: Folio
    reading: Folio

    def __post_init__(self):
        if not isinstance(self.original, Folio) or not isinstance(self.reading, Folio):
            raise TypeError("A paired strip takes two folios")
        if not 1 <= len(self.original) == len(self.reading) <= 4096:
            raise ValueError("Expected the same 1 to 4,096 marks in both views")
        object.__setattr__(self, "original", self.original.strip_labels())
        object.__setattr__(self, "reading", self.reading.strip_labels())

    def __len__(self):
        return len(self.original)

    @classmethod
    def from_observation(cls, field):
        """Capture a page from stream_camera.Reader.read before asking anything."""
        return cls(field.source, field.visual)

    @classmethod
    def from_answer(cls, reply, field="page"):
        """Extract an input field from a screenshot reading. Exclude the reply."""
        if reply.record["reader"] != "printed":
            raise ValueError("Select the Screenshots reader")
        if field == "page":
            a, b = "page", "view"
        elif field == "question":
            a, b = "capture", "question"
        else:
            raise ValueError("Choose page or question")
        original = reply.strips.get(a)
        if original is None or reply.record[
            "input" if field == "page" else "question_input"
        ] not in ("image", "paired"):
            raise ValueError("This field is a single stream")
        return cls(original.ink, reply.strips.get(b, original).ink)

    @property
    def eqr(self):
        words = lexicon()
        return pack(
            *(Carrier.make(words, v).payload for v in (self.original, self.reading))
        )

    @classmethod
    def loads(cls, data, *, limit=4096):
        layer = parts(data)
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 4096
        ):
            raise ValueError("Invalid cell limit")
        saved = []
        for raw in layer:
            strip = Carrier.receive(lexicon(), raw)
            if strip.corrections or not 1 <= len(strip.ink) <= limit:
                raise ValueError("Damaged or overlong visual sequence")
            saved.append(strip.ink)
        return cls(*saved)

    def select(self, start, stop):
        if not 0 <= start < stop <= len(self):
            raise ValueError("Invalid glyph interval")
        return type(self)(
            *(Folio(v.cells[start:stop]) for v in (self.original, self.reading))
        )

    def observation(self):
        """Rebuild a contact sheet from crops. Do not rerun the camera or infer page layout."""
        from .visual_dialogue.print_run import proof
        from .stream_camera import Observation

        sheet, boxes = proof(self.original)
        return Observation(
            sheet, self.original, self.reading, tuple(map(tuple, boxes)), ()
        )
