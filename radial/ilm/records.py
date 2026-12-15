"""Prepare media once, independently of the model. Paths in data records stay within a chosen root."""

from __future__ import annotations

from base64 import b64decode
import json
from pathlib import Path

from .tokens import Pieces
from ..glyph_input import as_glyph
from ..stream_folio import Folio

FILES = ("file", "image", "stream", "glyph", "frame")
IDS = ("bytes", "tokens", "qwen")


def token_input(name, values):
    if name == "bytes":
        if (
            not isinstance(values, list)
            or not 0 < len(values) <= 16384
            or not all(isinstance(x, str) for x in values)
        ):
            raise ValueError("Use a JSON array of base64 byte fragments")
        return Pieces.external([b64decode(s, validate=True) for s in values])
    if name == "tokens":
        return Pieces.native(values)
    if name == "qwen":
        return Pieces.partner(values)
    raise ValueError("Unknown token type")


class Media:
    def __init__(self, layer, *, root=None):
        self.layer = layer
        self.root = None if root is None else Path(root).resolve(strict=True)
        self.remaining = 64 << 20

    def file(self, name, path):
        if not isinstance(path, (str, Path)):
            raise ValueError("Expected a file path")
        file = Path(path)
        if self.root is not None:
            if file.is_absolute():
                raise ValueError("Use a relative path")
            file = (self.root / file).resolve(strict=True)
            if not file.is_relative_to(self.root):
                raise ValueError("File outside source directory")
        if not file.is_file():
            raise ValueError("Expected a regular file")
        limit = min(
            self.remaining, (1 << 18) if name in IDS else (2 << 20) if name == "file" else 64 << 20
        )
        with file.open("rb") as f:
            data = f.read(limit + 1)
        if not data or len(data) > limit:
            raise ValueError("Invalid source file size")
        self.remaining -= len(data)
        if name in IDS:
            return token_input(name, json.loads(data))
        if name == "file":
            return data.decode("utf8")
        if name == "glyph":
            return as_glyph(data)
        if name == "frame":
            return Folio.read(data)
        if name == "stream":
            return self.layer.unpack(data)
        if name == "image":
            return data
        raise ValueError("Unknown input type")

    def command(self, parts):
        if not parts or len(parts) > 256:
            raise ValueError("Use one to 256 parts")
        return self.layer.stream(
            *(
                value if name == "--text" else self.file(name.removeprefix("--"), value)
                for name, value in parts
            )
        )

    def field(self, spec):
        parts = spec if isinstance(spec, list) else [spec]
        if not 1 <= len(parts) <= 256:
            raise ValueError("Use one to 256 parts within a field")
        out = []
        for part in parts:
            if isinstance(part, str):
                part = {"text": part}
            if not isinstance(part, dict) or len(part) != 1:
                raise ValueError("A component must contain one key")
            ((name, value),) = part.items()
            if name == "text" and isinstance(value, str):
                out.append(value)
            elif name in IDS:
                out.append(token_input(name, value))
            elif name in FILES and self.root is not None:
                out.append(self.file(name, value))
            else:
                raise ValueError("Unknown component or missing media root")
        return self.layer.stream(*out)
