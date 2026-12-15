"""Prepare the offline display layer. No request or answer file is read here."""

import base64
import gzip
import hashlib
import json
from io import BytesIO
from pathlib import Path
import sys

from PIL import Image
from . import form_ink as ink
from .form_reader import public_entries

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "evidence/stream-v1/ancient/chronicle"
DATA = ROOT / ".local/stream-v1/ancient/chronicle"
PREPARED = DATA / "reader/material.json"
SOURCES = ("fonts-noto-cjk", "fonts-hanazono")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path, expected):
    raw = path.read_bytes()
    if not expected or sha(raw) != expected:
        raise ValueError(f"Unverified {path.name}")
    return raw


def b64(data):
    return base64.b64encode(data).decode("ascii")


def pack(data):
    return dict(bytes=len(data), sha=sha(data), data=b64(gzip.compress(data, compresslevel=7, mtime=0)))


def names(rows):
    return sorted({c for r in rows for c in [r["head"], *r["aliases"]]})


def closure(rows):
    # The ordinary print repertoire is independent of the evaluation texts.
    # Include all of GB2312 and first-plane Big5, plus the actual heading faces.
    chars = set(names(rows))
    chars.update(ink.TITLES)
    for a, b in [
        (32, 126),
        (160, 255),
        (0x2000, 0x206F),
        (0x3000, 0x303F),
        (0xFF01, 0xFF60),
        (0x3105, 0x312F),
    ]:
        chars.update(map(chr, range(a, b + 1)))
    for codec, first, last in (("gb2312", 0xA1, 0xF7), ("big5", 0xA4, 0xC6)):
        for a in range(first, last + 1):
            for t in range(0x40, 0xFF):
                try:
                    s = bytes((a, t)).decode(codec)
                except UnicodeDecodeError:
                    continue
                if len(s) == 1:
                    chars.add(s)
    return sorted(chars)


def types(rows):
    marks = []
    body = bytearray()
    for s in closure(rows):
        try:
            cell = ink.print_cell(s)
        except ValueError:
            continue
        marks.append(s)
        body.extend(cell)
    if not set(ink.TITLES) <= set(marks):
        raise ValueError("Unprinted key")
    fonts = set(ink.FALLBACK) | {ink.FACE[0]}
    bindings = {p: sha(ink.load_font(p)[2].read_bytes()) for p in sorted(fonts)}
    return dict(
        chars="".join(marks),
        tiles=pack(bytes(body)),
        fonts=bindings,
        absent=sorted(set(names(rows)) - set(marks)),
    )


def gallery(ed, folder=DATA / "plates"):
    records = public_entries(ed)
    photos = {}
    refs = []
    rows = []
    for r in records:
        keys = []
        for kind, h in zip(ink.NAMES, r["addresses"], strict=True):
            if h is None:
                keys.append(None)
                continue
            m = ed["files"][r["slots"][kind]]
            if m["license"] not in ("Public domain", "CC0", "CC0 1.0") or not m["page"].startswith(
                "https://commons.wikimedia.org/"
            ):
                raise ValueError("Check rights or source")
            data = read(folder / (h + ".png"), h)
            with Image.open(BytesIO(data)) as pic:
                if pic.size != (128, 128) or pic.mode != "L" or sha(pic.tobytes()) != m["raster"]:
                    raise ValueError("Wrong printed image")
            photos[h] = b64(data)
            keys.append(len(refs))
            refs.append(
                {
                    k: m[k]
                    for k in ("page", "file", "license", "creator", "timestamp", "png", "sha1", "raster")
                }
            )
        rows.append(
            dict(
                head=r["head"],
                names=r["aliases"],
                fields=keys,
                pron=r.get("kMandarin", ""),
                meaning=r.get("kDefinition", ""),
            )
        )
    assert (
        len(rows) == ed["summary"]["heads"]
        and len(refs) == ed["summary"]["used"]
        and len(photos) == ed["summary"]["distinct"]
    )
    return dict(rows=rows, refs=refs, art=photos)


def prepare(pin):
    source = json.loads(read(BASE / "plates.json", pin))
    legal = source["unicode_notice"]
    assert sha(legal.encode()) == source["unicode_license"]
    texts = ["Unihan 17.0.0\n" + legal]
    for name in SOURCES:
        texts.append(name + "\n" + (Path("/usr/share/doc") / name / "copyright").read_text())
    book = gallery(source)
    font = types(source["entries"])
    resources = dict(font=font, book=book, labels=ink.TITLES, notice="\n\n".join(texts), receipt=pin)
    tmp = PREPARED.with_suffix(".writing")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(
        json.dumps(resources, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
        encoding="utf8",
    )
    tmp.replace(PREPARED)
    print(
        "signed",
        sha(PREPARED.read_bytes()),
        PREPARED.stat().st_size,
        len(font["chars"]),
        len(book["rows"]),
        len(book["refs"]),
        len(book["art"]),
        len(font["absent"]),
    )


if __name__ == "__main__":
    prepare(sys.argv[1])
