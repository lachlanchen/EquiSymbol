"""Convert an anonymous visual stream, preserving every original RGBA cell."""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

from radial.ilm.tokens import lexicon, Pieces
from radial.stream_exchange import MAGIC as EQG
from radial.stream_folio import Folio, Glyph
from . import sign_register as register
from .visible_reply import Carrier


def field(source, drawing=False):
    if not source.is_file() or not 0 < source.stat().st_size <= register.MAX:
        raise ValueError("Use a bounded, nonempty source file")
    data = source.read_bytes()
    if len(data) > register.MAX:
        raise ValueError("Shorten the input")
    if drawing:
        from radial.ilm.paper import photo

        return Folio((Glyph.from_image(photo(data)),)), (), 0
    if data.startswith(register.MAGIC):
        r = register.unpack(data)
        return r.folio, r.unknown, sum(r.errors)
    if data.startswith(EQG):
        c = Carrier.receive(lexicon(), data)
        return c.ink, (), c.corrections
    if source.suffix.lower() in (".txt", ".json"):
        from radial.ilm.paper import BookInput

        raw = data.decode("utf-8-sig")
        piece = (
            raw if source.suffix.lower() == ".txt" else Pieces.native(json.loads(raw))
        )
        return BookInput("trained").stream(piece).visual.strip_labels(), (), 0
    # A frame explicitly identifies marks. Refuse to guess how to cut a
    # photograph here. The fitted page and line readers perform that task.
    return Folio.read(data).strip_labels(), (), 0


def write(cells, unknown, dest):
    key = dest.suffix.lower()
    record = {"marks": len(cells), "pixels_sha256": cells.fingerprint}
    if key == ".eqw":
        packet = register.pack(cells, unknown=unknown)
        data = packet.payload
        restored = register.unpack(data)
        if packet.unknown != restored.unknown or packet.peak != restored.peak:
            raise ArithmeticError("Mismatched register map")
        actual = restored.folio
        record.update(
            peak=packet.peak, unspelled=list(packet.unknown), saved=packet.plan.saved
        )
    elif key == ".eqg":
        carrier = Carrier.make(lexicon(), cells)
        data = carrier.payload
        actual = carrier.ink
        record["spelling"] = "Reader infers labels again from the pictures"
    elif key == ".png":
        if not cells.cells:
            raise ValueError("A frame needs at least one mark")
        pages = cells.pages()
        data = next(pages)
        if next(pages, None) is not None:
            raise ValueError("The stream needs several frames. Choose .eqg or .eqw")
        actual = Folio.read(data)
        record["spelling"] = "Pictures only"
    else:
        raise ValueError("The destination must end with .eqw, .eqg or .png")
    if actual != cells:
        raise ValueError("Output would change a visible mark")
    with dest.open("xb") as f:
        f.write(data)
    return dict(**record, bytes=len(data), file_sha256=sha256(data).hexdigest())


def main(argv=None):
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "input",
        type=Path,
        help="EQG, EQW, a framed strip, UTF-8 .txt or native IDs in .json",
    )
    p.add_argument(
        "--drawing",
        action="store_true",
        help="Read a single supplied picture as one mark",
    )
    p.add_argument(
        "--out", type=Path, required=True, help="New .eqw, .eqg or single framed .png"
    )
    args = p.parse_args(argv)
    try:
        field_in, unknown, corrections = field(args.input, args.drawing)
        result = write(field_in, unknown, args.out)
    except (ValueError, OSError, TypeError, IndexError) as error:
        p.error(str(error))
    print(json.dumps(dict(**result, corrected_signs=corrections), ensure_ascii=False))


if __name__ == "__main__":
    main()
