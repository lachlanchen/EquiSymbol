"""Arrange an EQG packet for reading or restore a packet from a proof sheet."""

import argparse
import json
from pathlib import Path

from PIL import Image
from radial.ilm.tokens import lexicon
from radial.stream_folio import PIXELS, SIDE, png
from .visible_reply import Carrier
from .visual_dialogue import ink_spacing


def make(packet, *, grid=False, paragraph=False):
    """Return an image and a geometric cut map. No transcripts persist."""
    bank = lexicon()
    source = Carrier.receive(bank, packet)
    if source.corrections or Carrier.make(bank, source.ink).payload != packet:
        raise ValueError("Use an uncorrected canonical EQG packet")
    image, layout = ink_spacing.display(source.ink, close=not grid, paragraph=paragraph)
    if recover(image, layout) != packet:
        raise ArithmeticError("Glyph round trip changed a canonical packet")
    return image, layout


def recover(page, layout):
    return Carrier.make(lexicon(), ink_spacing.checked(page, layout)).payload


def unpack(folder):
    path = Path(folder)
    info = path / "cuts.json"
    if info.stat().st_size > 8 << 20:
        raise ValueError("Unexpected geometry file")
    record = json.loads(info.read_bytes())
    with Image.open(path / "sheet.png", formats=("PNG",)) as image:
        if (
            max(image.size) > SIDE
            or image.width * image.height > PIXELS
            or image.mode != "RGBA"
            or image.n_frames != 1
        ):
            raise ValueError("Supply the original single RGBA sheet")
        return recover(image, record)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--glyphs", type=Path, help="Canonical packet to print")
    source.add_argument(
        "--sheet", type=Path, help="Folder with sheet.png and cuts.json"
    )
    option = parser.add_mutually_exclusive_group()
    option.add_argument(
        "--paragraph", action="store_true", help="Prefer breaks at physical word spaces"
    )
    option.add_argument("--grid", action="store_true", help="Keep full untrimmed cells")
    parser.add_argument(
        "--out", type=Path, required=True, help="New folder or new EQG file"
    )
    a = parser.parse_args(argv)
    if a.sheet is not None:
        if a.grid or a.paragraph:
            parser.error("Layout options apply only to --glyphs")
        packet = unpack(a.sheet)
        with a.out.open("xb") as fp:
            fp.write(packet)
        report = dict(packet_bytes=len(packet))
    else:
        if a.glyphs.stat().st_size > 24 << 20:
            raise ValueError("Supply a bounded stream")
        packet = a.glyphs.read_bytes()
        image, layout = make(packet, grid=a.grid, paragraph=a.paragraph)
        a.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        (a.out / "sheet.png").write_bytes(png(image))
        (a.out / "cuts.json").write_text(
            json.dumps(layout, separators=(",", ":")) + "\n"
        )
        if unpack(a.out) != packet:
            raise ArithmeticError("PNG check failed")
        report = dict(
            cells=len(layout["cells"]),
            size=image.size,
            merged_positions_at_native_size=layout["positions"],
        )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
