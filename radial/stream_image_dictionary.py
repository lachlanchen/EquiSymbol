"""An alphabet made of pictures. Both sides can be disjoint from Unicode."""

from __future__ import annotations
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import cv2
from PIL import Image, ImageOps
import torch

from radial.stream_folio import Folio, Glyph, NotFolio, size_ok, MAX_BYTES
from radial.stream_typebank import Matcher

WEIGHTS = Path(__file__).resolve().parents[1] / "models/glyph-stream/reading/reader.safetensors"
PIN = "60447ea938ac2d7d41c8fb07b7008e1ecd8369497f6b9b6ee0cbc0c2f844e9b3"


def load():
    return Matcher.restore(WEIGHTS, PIN)


def read(paths):
    """An original visual stream or a sequence of single-sign photographs."""
    result = []
    pixels = 0
    for path in paths:
        if Path(path).stat().st_size > MAX_BYTES:
            raise ValueError("oversize input")
        raw = Path(path).read_bytes()
        with Image.open(BytesIO(raw)) as im:
            if not size_ok(*im.size):
                raise ValueError("oversize image")
            pixels += im.width * im.height
            if pixels > 64_000_000:
                raise ValueError("split the bank into smaller parts")
            im = ImageOps.exif_transpose(im)
            try:
                result.extend(Folio.read(im).cells)
            except NotFolio:
                result.append(Glyph.from_image(im))
    if not result:
        raise ValueError("empty image stream")
    return Folio(tuple(result))


def store(folio, root, prefix):
    files = {}
    pages = []
    for i, raw in enumerate(folio.pages()):
        dest = root / f"{prefix}-{i:03}.png"
        dest.write_bytes(raw)
        data = dest.read_bytes()
        files[dest.name] = sha256(data).hexdigest()
        pages.append(data)
    assert Folio.join(pages).fingerprint == folio.fingerprint
    return files


def write(root, bank, query, values=None):
    if root.exists():
        raise FileExistsError("Choose a new output directory")
    root.mkdir(parents=True)
    match = load().reference(
        [Folio((c.anonymous(),)) for c in bank.cells],
        query.strip_labels(),
        values=None if values is None else values.strip_labels(),
    )
    d = match.decision
    dest = root / "addresses.bin"
    dest.write_bytes(d.packet)
    report = dict(
        format="picture-dictionary.1",
        encoder=PIN,
        bank=bank.fingerprint,
        values=(values if values is not None else bank).fingerprint,
        embeddings=d.bank,
        packet=sha256(dest.read_bytes()).hexdigest(),
        input=store(match.query, root, "source"),
        matched=store(match.selected, root, "selected"),
        positions=[
            dict(index=i, score=s, gap=g) for i, s, g in zip(d.addresses, d.scores, d.leads, strict=True)
        ],
    )
    (root / "match.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(args):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bank", nargs="+", required=True, type=Path)
    cli.add_argument("--query", nargs="+", required=True, type=Path)
    cli.add_argument("--values", nargs="+", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    p = cli.parse_args(args)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    res = write(p.out, read(p.bank), read(p.query), read(p.values) if p.values else None)
    print(json.dumps(res, allow_nan=False))


if __name__ == "__main__":
    main(sys.argv[1:])
