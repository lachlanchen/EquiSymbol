"""Compare a picture with historical examples and save both images for reuse."""

from __future__ import annotations

import os
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import torch

from .stream_exchange import loads, dumps, MAGIC
from .stream_ink_sheet import sheet, unpack
from .stream_folio import png, Folio
from .stream_sign_volume import Volume


def source(raw, joint=None):
    if raw.startswith(b"<"):
        return unpack(raw)
    if raw.startswith(MAGIC) and joint is None:
        raise ValueError("A shared alphabet is required for an EquiSymbol carrier")
    return raw


def deliver(folio, joint=None):
    marks = folio.strip_labels()
    images = sheet(marks)
    if unpack(images).fingerprint != marks.fingerprint:
        raise ValueError("Image transfer failed")
    out = {"html": images}
    if joint is not None:
        code = dumps(joint.encode(marks))
        if joint.read(loads(code, joint)).cells.fingerprint != marks.fingerprint:
            raise ValueError("Symbol transfer failed")
        out["eqg"] = code
    return out


def display(reading, joint=None):
    images = {}
    for base, cell in (
        ("input", reading.source),
        ("answer", reading.answer),
        ("example", reading.example),
    ):
        if cell is None:
            continue
        images[base + ".png"] = png(cell.original())
        images.update({base + "." + k: b for k, b in deliver(Folio((cell,)), joint).items()})
    if reading.example is not None:
        images.update({"comparison." + k: b for k, b in deliver(reading.pair, joint).items()})
    return images


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("drawing", type=Path, help="One image, a one-cell HTML sheet or a one-cell .eqg")
    a.add_argument("--index", required=True, help="SHA-256 of the installed local sign index")
    a.add_argument("--output", required=True, type=Path, help="New directory")
    a.add_argument("--eqg", action="store_true", help="Also export reversible EquiSymbol records")
    a.add_argument(
        "--pictures-only",
        action="store_true",
        help="Read pictures without loading a classifier or any spelling proposals",
    )
    args = a.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    if not args.drawing.is_file() or not 0 < args.drawing.stat().st_size <= 40_000_000:
        a.error("Choose a nonempty image or stream of at most 40 MB")
    dest = args.output
    if dest.exists():
        a.error("Choose a new directory")
    raw = args.drawing.read_bytes()
    joint = None
    if args.eqg or raw.startswith(MAGIC):
        from .stream_selection_base import lexicon

        joint = lexicon()[1]
    with Volume.load(args.index, pictures_only=args.pictures_only) as eye:
        answer = eye.read(source(raw, joint), joint=joint)
    files = display(answer, joint if args.eqg else None)
    description = answer.report()
    if args.pictures_only:
        for k in ("name", "proposed", "literal"):
            description.pop(k)
    receipt = {
        "release": args.index,
        "raw_sha256": sha256(raw).hexdigest(),
        "result": description,
        "files": {n: sha256(b).hexdigest() for n, b in files.items()},
    }
    payload = json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        place = Path(temp)
        for n, b in files.items():
            (place / n).write_bytes(b)
        (place / "receipt.json").write_text(payload + "\n", encoding="utf-8")
        if dest.exists():
            raise FileExistsError(dest)
        place.rename(dest)
    print(payload)


if __name__ == "__main__":
    main()
