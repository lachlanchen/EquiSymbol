"""Two-track letter intake for the local page reader.

The camera sees one picture. The writer sees only image addresses from its
proposed layer. A readable string or native ID list is a display product.
"""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from radial.ilm.tokens import Pieces, lexicon, vocabulary
from tools.read_glyphs import Reading, Layer
from equisymbol.paired_stream import PairedStrip, parts
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue.print_run import proof

from . import marks, camera

MAX = 16 << 20


def meaning(glyph):
    bank = marks.palette()
    return bank.readings.get(marks.pixels(glyph)) or lexicon().known(glyph)


def stamp(raw):
    return sha256(raw).hexdigest()


def show_pair(packet, model, patch):
    pair = PairedStrip.loads(packet)

    def layer(data, stream):
        chars = tuple(map(meaning, stream.cells))
        names = "".join(k or "\ufffc" for k in chars)
        ids = None if None in chars else vocabulary().encode(names)
        if ids is not None and Pieces.native(list(ids)).text != names:
            raise ValueError("These glyphs lack a reversible ID list")
        try:
            picture, boxes = proof(stream)
        except ValueError:
            picture = None
            boxes = ()
        return (
            Layer(data, picture, dict(ids=ids, boxes=boxes, sha256=stamp(data))),
            names,
            chars.count(None),
        )

    base, top = parts(packet)
    original, _, unknown = layer(base, pair.original)
    proposed, text, missing = layer(top, pair.reading)
    info = dict(
        text=text,
        count=len(pair),
        eqr_sha256=stamp(packet),
        model=model,
        update=patch,
        anonymous=missing,
        unassigned_original=unknown,
        original=original.description,
        proposed=proposed.description,
    )
    return Reading(text, packet, original, proposed, info)


@dataclass
class Field:
    packet: bytes
    kind: str
    site: dict | None = None


class Port:
    def __init__(self, sensor, model, patch):
        self.sensor, self.model, self.patch = sensor, model, patch

    def field(self, value):
        if isinstance(value, Path):
            if not 0 < value.stat().st_size <= MAX:
                raise ValueError("Use a nonempty file up to 16 MiB")
            suffix = value.suffix.lower()
            if suffix == ".txt":
                value = value.read_text("utf-8")
            elif suffix == ".json":
                value = json.loads(value.read_text("utf-8"))
                if not isinstance(value, list):
                    raise ValueError("Expected a native token array")
            else:
                value = value.read_bytes()
        if isinstance(value, bytes):
            if not 0 < len(value) <= MAX:
                raise ValueError("Use a nonempty input up to 16 MiB")
            if value.startswith(b"eqread01"):
                PairedStrip.loads(value)
                return Field(value, "paired")
            if value.startswith(b"eqglyph\x01"):
                carrier = Carrier.receive(lexicon(), value)
                if carrier.corrections:
                    raise ValueError("Check the original glyph file")
                return Field(PairedStrip(carrier.ink, carrier.ink).eqr, "single")
            with Image.open(
                BytesIO(value), formats=("PNG", "JPEG", "WEBP", "BMP")
            ) as im:
                return self.field(im)
        if isinstance(value, (list, tuple)):
            return Field(marks.palette().typed(Pieces.native(value).text).eqr, "tokens")
        if isinstance(value, str):
            return Field(marks.palette().typed(value).eqr, "text")
        if not isinstance(value, Image.Image):
            raise TypeError("Supply text, native IDs, a printed image, EQR or EQG")
        if self.sensor is None:
            raise ValueError("Load a camera to read a photograph")
        image = camera.picture(value)
        seen = self.sensor(image)
        packet = seen.stream.eqr
        loaded = PairedStrip.loads(packet)
        if loaded != seen.stream:
            raise ValueError("An input strip could not be reopened")
        n = camera.witness(image, loaded, seen.cuts)
        return Field(
            packet,
            "image",
            dict(
                rgba=seen.source,
                size=list(seen.size),
                source=stamp(packet),
                regions=[],
                parts=[],
                cuts=seen.cuts,
                rows=seen.regions,
                crops=n,
                joins=len(seen.cuts) - n,
            ),
        )

    def read(self, packet):
        if not isinstance(packet, bytes) or not packet.startswith(b"eqread01"):
            raise ValueError("The page writer accepts a two-layer glyph field")
        return show_pair(packet, self.model, self.patch)
