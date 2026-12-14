"""Project native or external UTF-8 pieces onto a shaped, anonymous page.

Byte boundaries and glyph boundaries are independent. Keep their exact overlap.
A reading may be returned only for unchanged cells backed by original text.
"""

from __future__ import annotations

from base64 import b64decode
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from .glyph_input import assemble, Sequence
from .stream_codec import StreamCodec
from .stream_selection_base import ROOT, CARD, PIN, CODEC, asset


@lru_cache(maxsize=1)
def vocabulary():
    record = json.loads(asset(ROOT, CARD, PIN).read_bytes())
    return StreamCodec.load(asset(ROOT, CODEC, record["bindings"][CODEC]))


@lru_cache(maxsize=1)
def partner_bytes():
    """Read the local Qwen3-VL byte merges only. No decoder weights or hidden roles."""
    from .stream_actions import Alphabet

    return Alphabet.qwen(None)


@dataclass(frozen=True)
class Pieces:
    text: str
    boundary: tuple[int, ...]
    kind: str
    digest: str

    @classmethod
    def external(cls, parts, *, kind="utf8"):
        """A foreign tokenizer can pass raw bytes, even if a piece splits a character."""
        if not isinstance(parts, (tuple, list)) or not 1 <= len(parts) <= 16384:
            raise ValueError("Expected at most 16384 byte pieces")
        offsets = [0]
        h = sha256(b"visual-pieces/1")
        for p in parts:
            if not isinstance(p, bytes) or not len(p) or offsets[-1] + len(p) > 16384:
                raise ValueError("Invalid or oversized UTF-8 part")
            h.update(len(p).to_bytes(2, "little"))
            h.update(p)
            offsets.append(offsets[-1] + len(p))
        text = b"".join(parts).decode("utf-8", errors="strict")
        if len(text) > 4096:
            raise ValueError("Over 4096 scalar values")
        return cls(text, tuple(offsets), kind, h.hexdigest())

    @classmethod
    def native(cls, ids):
        if not isinstance(ids, (tuple, list)) or not 1 <= len(ids) <= 16384:
            raise ValueError("Expected a native token array")
        codec = vocabulary()
        text = codec.decode(ids)
        row = cls.external([codec.vocabulary[i] for i in ids], kind="native")
        if row.text != text:
            raise ValueError("Bytes did not round trip")
        return row

    @classmethod
    def partner(cls, ids):
        if not isinstance(ids, (tuple, list)) or not 1 <= len(ids) <= 16384:
            raise ValueError("Expected a Qwen token array")
        tokens = partner_bytes().words
        if any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(tokens) for i in ids):
            raise ValueError("Use content tokens only")
        return cls.external([tokens[i] for i in ids], kind="qwen3-vl")

    def coordinates(self, offsets):
        """Each row contains (piece, first byte within it, exclusive byte end)."""
        cumulative = [0]
        for c in self.text:
            cumulative.append(cumulative[-1] + len(c.encode()))
        if (
            offsets[0] != 0
            or offsets[-1] != len(self.text)
            or any(a >= b for a, b in zip(offsets, offsets[1:]))
        ):
            raise ValueError("Unaligned printed source")
        points = self.boundary
        rows = []
        for i, j in zip(offsets, offsets[1:]):
            lo, hi = cumulative[i], cumulative[j]
            p = bisect_right(points, lo) - 1
            chunks = []
            while lo < hi:
                end = min(hi, points[p + 1])
                chunks.append([p, lo - points[p], end - points[p]])
                lo = end
                p += 1
            rows.append(chunks)
        return rows


@dataclass(frozen=True)
class Message:
    entry: Sequence
    readings: tuple[str | None, ...]

    @property
    def visual(self):
        return self.entry.visual

    @property
    def index(self):
        return self.entry.index

    def interpret(self, answer, *, partner=False):
        expected = self.visual.take(range(answer.start, answer.stop))
        if expected != answer.pictures:
            raise ValueError("Output does not match the supplied source at that address")
        inherited = self.readings[answer.start : answer.stop]
        if len(inherited) != len(expected):
            raise ValueError("Changed text alignment")
        result = dict(cells=inherited, text=None, native_ids=None)
        if None not in inherited:
            text = "".join(inherited)
            result.update(text=text, native_ids=vocabulary().encode(text))
        if partner:
            result["qwen_ids"] = (
                None if result["text"] is None else partner_bytes().encode(result["text"])
            )
        return result


def token_file(option, filename):
    with Path(filename).open("rb") as stream:
        data = stream.read(262145)
    if len(data) > 262144:
        raise ValueError("Use a JSON array up to 256 KiB per token file")
    parts = json.loads(data)
    if option == "--qwen":
        return Pieces.partner(parts)
    if option == "--tokens":
        return Pieces.native(parts)
    if not isinstance(parts, list) or not all(isinstance(x, str) for x in parts):
        raise ValueError("Expected base64 strings")
    return Pieces.external([b64decode(x, validate=True) for x in parts])


def build(layer, parts):
    """Assemble text, tokens, frames, standalone marks, images and saved packets."""
    if not parts or len(parts) > 256:
        raise ValueError("Supply 1 to 256 parts")
    inputs = []
    projections = []
    for key, value in parts:
        projection = None
        if key in ("--tokens", "--bytes", "--qwen"):
            projection = token_file(key, value)
            key, value = "--text", projection.text
        inputs.append((key, value))
        projections.append(projection)
    document = assemble(layer, inputs)
    records = []
    readings = []
    for info, (_, value), part in zip(document.index, inputs, projections, strict=True):
        info = dict(info)
        if info["kind"] == "text":
            offsets = info["offsets"]
            if part is not None:
                info["tokenizer"] = part.kind
                info["boundaries"] = part.boundary
                info["pieces"] = part.coordinates(offsets)
                info["bytes_sha256"] = part.digest
            readings.extend(value[i:j] for i, j in zip(offsets, offsets[1:]))
        else:
            readings.extend([None] * (info["stop"] - info["start"]))
        records.append(info)
    if len(readings) != len(document.visual):
        raise ValueError("Piece and glyph intervals disagree")
    return Message(Sequence(document.visual, tuple(records)), tuple(readings))
