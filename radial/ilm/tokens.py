"""Content token adapters for a caller. These never pass token IDs to the neural reader."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NATIVE = "98de8154a5583711163b1229caeb972dcd8a5fa31c4a4e8e209cad2c9d7ed4ed"
TILES = "d81d3c7ca1749f60718dec6b309125b5611aed20cdd8c124e1bd5ec4d1f2fea7"
QWEN = "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"


@lru_cache(maxsize=1)
def vocabulary():
    from ..stream_codec import StreamCodec

    p = ROOT / "models/glyph-stream/bytes.json"
    if sha256(p.read_bytes()).hexdigest() != NATIVE:
        raise ValueError("Native alphabet changed")
    return StreamCodec.load(p)


@lru_cache(maxsize=1)
def lexicon():
    from ..stream_actions import Alphabet, Spellings
    from ..stream_raster import Tiles
    from ..stream_tape import Joint

    atlas = Tiles.load(ROOT / "models/glyph-stream/tiles", expected=TILES)
    return Joint(Alphabet.native(Spellings(atlas), vocabulary()))


@lru_cache(maxsize=1)
def partner_bytes(path=None):
    """Optional byte merges. Keep text literal, disallow control IDs and check every byte."""
    from tokenizers import Tokenizer
    from ..stream_actions import Alphabet

    file = ROOT / ".local/multimodal/base/tokenizer.json" if path is None else Path(path)
    with file.open("rb") as f:
        raw = f.read(7032404)
    if sha256(raw).hexdigest() != QWEN:
        raise ValueError("Check the optional Qwen3-VL tokenizer")
    spec = json.loads(raw)
    spec.update(added_tokens=[], normalizer=None)
    vocab = spec["model"]["vocab"]
    # Map byte-level BPE's printable proxies to raw bytes. A piece can split a scalar.
    missing = (*range(33), *range(127, 161), 173)

    def raw_piece(word):
        return bytes(n if n < 256 else missing[n - 256] for n in map(ord, word))

    words = tuple(raw_piece(w) for w in sorted(vocab, key=vocab.get))
    encoder = Tokenizer.from_str(json.dumps(spec, ensure_ascii=False))
    return Alphabet(None, words, lambda s: encoder.encode(s, add_special_tokens=False).ids)


@dataclass(frozen=True)
class Pieces:
    """Immutable byte runs. A source packet carries its boundaries independent of its printing."""

    parts: tuple[bytes, ...]
    kind: str = "utf8"

    def __post_init__(self):
        if (
            not isinstance(self.parts, tuple)
            or not 1 <= len(self.parts) <= 16384
            or any(not isinstance(x, bytes) or not x for x in self.parts)
            or sum(map(len, self.parts)) > 16384
        ):
            raise ValueError("Expected nonempty byte pieces up to 16 KiB")
        if len(self.text) > 4096:
            raise ValueError("Use at most 4096 Unicode scalars per token input")

    @classmethod
    def external(cls, parts, *, kind="utf8"):
        if not isinstance(parts, (list, tuple)):
            raise ValueError("Supply raw byte strings")
        return cls(tuple(parts), kind)

    @classmethod
    def _ids(cls, ids, table, source):
        if (
            not isinstance(ids, (tuple, list))
            or not 1 <= len(ids) <= 16384
            or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(table) for i in ids)
        ):
            raise ValueError("Use content IDs only")
        return cls(tuple(table[i] for i in ids), source)

    @classmethod
    def native(cls, ids):
        return cls._ids(ids, vocabulary().vocabulary, "native")

    @classmethod
    def partner(cls, ids):
        return cls._ids(ids, partner_bytes().words, "qwen3-vl")

    @property
    def text(self):
        return b"".join(self.parts).decode("utf8")

    @property
    def digest(self):
        result = sha256(b"visual-pieces/1")
        for b in self.parts:
            result.update(len(b).to_bytes(2, "little"))
            result.update(b)
        return result.hexdigest()

    @property
    def boundary(self):
        from itertools import accumulate

        return tuple(accumulate(map(len, self.parts), initial=0))

    def coordinates(self, offsets):
        """Return [piece, first byte, exclusive end] chunks in logical order for every cell."""
        text = self.text
        if (
            len(offsets) < 2
            or offsets[0] != 0
            or offsets[-1] != len(text)
            or any(i >= j for i, j in zip(offsets, offsets[1:]))
        ):
            raise ValueError("Incomplete glyph alignment")
        rows = []
        p = byte = 0
        for i, j in zip(offsets, offsets[1:]):
            row = []
            left = len(text[i:j].encode())
            while left:
                used = min(len(self.parts[p]) - byte, left)
                row.append([p, byte, byte + used])
                left -= used
                byte += used
                if byte == len(self.parts[p]):
                    p += 1
                    byte = 0
            rows.append(row)
        if p != len(self.parts) or byte:
            raise ValueError("Unconsumed token bytes")
        return rows


def compatible(x):
    """Accept the original Pieces class if the caller has already loaded that module."""
    if isinstance(x, Pieces):
        return x
    from sys import modules

    old = modules.get("radial.stream_token_marks")
    cls = getattr(old, "Pieces", ())
    if isinstance(x, cls):
        b = x.text.encode()
        converted = Pieces.external([b[i:j] for i, j in zip(x.boundary, x.boundary[1:])], kind=x.kind)
        if (x.digest, x.boundary, x.text) != (converted.digest, converted.boundary, converted.text):
            raise ValueError("Inconsistent token content")
        return converted
    return x
