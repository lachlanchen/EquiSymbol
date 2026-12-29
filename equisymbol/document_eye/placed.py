"""A single file for the positioned marks that enter a conversation.

There is no filename, path, OCR text or catch-all photograph in this format.
Each frame is the authenticated layout index or one of its ordered EQG blocks.
"""

from __future__ import annotations

from base64 import b64decode
from hashlib import sha256
from struct import Struct
from PIL.Image import Image

from equisymbol.language import Source, see
from equisymbol.visual_dialogue import fragment_page as fragment, layout
from radial.stream_exchange import MAGIC as STRIP
from radial.stream_folio import Glyph
from . import desk, pages

MAGIC = b"EQPpos01"
LENGTH = Struct(">I")
LIMIT = pages.MAX_FILE


def size(source: Source):
    return len(MAGIC) + 32 + sum(LENGTH.size + len(b) for b in source.files.values())


def pack(source: Source):
    """Frame the already authenticated stream. A plain strip is an EQG."""
    if not isinstance(source, Source) or "page.bin" not in source.files:
        raise ValueError("Use a page with positions")
    if size(source) > LIMIT:
        raise ValueError("Split the page before transferring its marks")
    payloads = source.files
    _, locations, _ = fragment.parse(payloads["page.bin"])
    names = ["page.bin", *(fragment.chunk_name(i) for i in range(len(locations)))]
    if set(names) != set(payloads):
        raise ValueError("A page must contain all and only its own mark packets")
    parts = [MAGIC]
    for name in names:
        b = payloads[name]
        parts.extend((LENGTH.pack(len(b)), b))
    content = b"".join(parts)
    return content + sha256(content).digest()


def unpack(raw: bytes):
    """Validate lengths and addresses, then require visual and overlap checks."""
    if (
        not isinstance(raw, bytes)
        or not len(MAGIC) + 36 < len(raw) <= LIMIT
        or not raw.startswith(MAGIC)
    ):
        raise ValueError("Expected a positioned page")
    stop = len(raw) - 32
    cursor = len(MAGIC)
    if sha256(memoryview(raw)[:stop]).digest() != raw[stop:]:
        raise ValueError("Changed page data")

    def frame(maximum):
        nonlocal cursor
        if cursor + 4 > stop:
            raise ValueError("Incomplete page")
        n = LENGTH.unpack_from(raw, cursor)[0]
        cursor += 4
        if n == 0 or n > maximum or cursor + n > stop:
            raise ValueError("Wrong page length")
        b = raw[cursor : cursor + n]
        cursor += n
        return b

    data = {"page.bin": frame(fragment.MAX_INDEX)}
    _, blocks, _ = fragment.parse(data["page.bin"])
    for i, (_, digest) in enumerate(blocks):
        blob = frame(fragment.MAX_CHUNK)
        if sha256(blob).digest() != digest:
            raise ValueError("Different mark block")
        data[fragment.chunk_name(i)] = blob
    if cursor != stop:
        raise ValueError("Unexpected data after the final mark")
    return Source(data)


def item(request):
    if not isinstance(request, dict):
        raise ValueError("Expected an input")
    if request.get("kind") != "eqp":
        return desk.part(request)
    if set(request) != {"kind", "value"} or not isinstance(request["value"], str):
        raise ValueError("Wrong page request")
    if len(request["value"]) > 4 * ((LIMIT + 2) // 3):
        raise ValueError("Large page")
    return unpack(b64decode(request["value"], validate=True))


def image(value):
    """Cameras that expect pixels see the reconstructed plane."""
    return value.image if isinstance(value, Source) else value


def read(chat, writer, question, *, page=None, follow=False):
    """Intercept the writer's own positioned input once. Do not rescan packets."""
    frozen = {}

    def prepare(value, label):
        if isinstance(value, Source):
            src = value
        elif (
            isinstance(value, Image)
            or isinstance(value, bytes)
            and not value.startswith(STRIP)
        ):
            src = writer.see(value)
        else:
            return value
        if "page.bin" in src.files:
            frozen[label] = src
        return src

    q = prepare(question, "question")
    source = prepare(page, "page")
    out = chat.ask(q, page=source, follow=follow)
    for label, source in frozen.items():
        descriptor = out.record[label]
        if descriptor["kind"] != "positioned" or descriptor["rgb"] != pages.identity(
            source.image
        ):
            raise ArithmeticError("Positioned source changed")
        status = dict(packet_bytes=size(source), available=size(source) <= LIMIT)
        out.record.setdefault("transport", {})[label] = status
        if status["available"]:
            name = label + ".eqp"
            blob = pack(source)
            out.files[name] = blob
            out.record["sha256"][name] = pages.sha(blob)
    return out


def overlay(source, donor):
    """Replace affected regions from another version on the same physical grid."""
    page = source.read().page
    if page is None or page.size != donor.size or donor.mode != "RGB":
        raise ValueError("Use the same size and orientation")
    changes = {}
    for j, (place, old) in enumerate(zip(page.places, page.words.cells, strict=True)):
        replacement = Glyph.from_image(donor.crop(place.box)).anonymous()
        if old != replacement:
            changes[j] = replacement
    frame = page.render(changes=changes)
    return see(layout.Page.take(frame, page.places)), tuple(changes)
