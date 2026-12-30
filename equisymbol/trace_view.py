"""A single, offline document. Case content enters text nodes or typed data URLs."""

from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path

HOME = Path(__file__).resolve().parent


def encode(raw):
    return b64encode(raw).decode("ascii")


def one(record, files, **attributes):
    return dict(record=record, **attributes), {
        sha256(v).hexdigest(): v for v in files.values()
    }


def build(cases):
    sheet = (HOME / "trace_view.html").read_text(encoding="utf8")
    program = (HOME / "trace_view.js").read_text(encoding="utf8")
    if "</script" in program.lower():
        raise ValueError("Use text nodes for displayed content")
    rows = []
    blobs = {}
    for row, parts in cases:
        rows.append(row)
        for digest, b in parts.items():
            if sha256(b).hexdigest() != digest:
                raise ValueError("Invalid source digest")
            blobs.setdefault(digest, encode(b))
    if not rows:
        raise ValueError("Missing glyph records")
    payload = json.dumps(
        dict(items=rows, blobs=blobs),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return (
        sheet.replace("@HASH@", "sha256-" + encode(sha256(program.encode()).digest()))
        .replace("@SCRIPT@", program)
        .replace("@DATA@", encode(payload.encode()))
        .encode()
    )
