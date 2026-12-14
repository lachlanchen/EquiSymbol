"""Clean a horizontal row of predicted drawings, or fill marked positions.

Keep both original and printed frames. Identification is an optional later
operation. With --ink the public readout needs no language or page model.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import torch

from . import stream_page_fill as fill
from . import stream_small_print as small
from .fill_glyphs import encode, receive, speech, read


def run(args):
    torch.set_num_threads(1)
    dest = args.output
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Use a new output directory")
    if not 0 <= args.threshold <= 1 or args.threshold != 0.8 and not args.read:
        raise ValueError("Use --read with a name threshold from 0 to 1")
    if args.ink is not None and (args.composed or args.marker or args.holes or args.illustrated):
        raise ValueError("--ink already contains the complete predicted row")
    meta = {"release": small.DECISION, "picture_bank": small.BANK.name, "positions": None, "page": None}
    joint = None
    if args.packet:
        from .stream_selection_base import lexicon

        joint = lexicon()[1]
    if args.ink is not None:
        raw = read(args.ink, 2)
        fill.read_sheet(raw)
        printer = small.load_printer(device=args.device)
        choice = printer.apply(raw)
        views = {
            "original": (choice.original, fill.page_of(choice.original)),
            "printed": (choice.printed, fill.page_of(choice.printed)),
        }
    else:
        original, holes = receive(joint, args)
        if not holes:
            raise ValueError("Specify --marker or --holes to draw")
        pair = small.CompactFill.load(device=args.device)
        answer = pair.render(original, holes)
        choice = answer.selection
        views = {
            k: (v.marks, v.apply(original))
            for k, v in (("original", answer.raw), ("printed", answer.printed))
        }
        meta.update(page=original.fingerprint, positions=list(holes), writer=pair.artist.weights)
        del pair
    meta.update(physical_addresses=choice.addresses, image_log_probabilities=choice.logp, views={})
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as path:
        tmp = Path(path) / "projection"
        tmp.mkdir()
        for name, (ink, page) in views.items():
            out = tmp / name
            out.mkdir()
            file = out / "ink.png"
            file.write_bytes(ink)
            reopened = fill.page_of(file.read_bytes())
            if (page if meta["positions"] is None else page.take(tuple(meta["positions"]))) != reopened:
                raise ArithmeticError("Inconsistent visible glyphs")
            encode(out / "answer", page, joint)
            meta["views"][name] = dict(
                ink_sha256=sha256(ink).hexdigest(), visual=page.fingerprint, cells=len(page)
            )
        if args.read:
            reader = fill.Interpreter.load(device=args.device)
            for name, info in meta["views"].items():
                reading = reader.read((tmp / name / "ink.png").read_bytes())
                info["reading"] = speech(reading, args.threshold)
                if info["reading"]["input_sha256"] != info["ink_sha256"]:
                    raise ArithmeticError("Reading not attached to saved ink")
        meta["files"] = {
            str(f.relative_to(tmp)): sha256(f.read_bytes()).hexdigest()
            for f in sorted(tmp.rglob("*"))
            if f.is_file()
        }
        (tmp / "result.json").write_text(
            json.dumps(meta, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
        )
        tmp.rename(dest)
    return meta


def parse():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--ink",
        type=Path,
        help="One 16-pixel-high grayscale PNG, one 16-pixel square per generated mark",
    )
    g.add_argument("--text")
    g.add_argument("--stream", type=Path)
    g.add_argument("--frames", type=Path, nargs="+")
    g.add_argument("--scan", type=Path)
    h = p.add_mutually_exclusive_group()
    h.add_argument("--marker")
    h.add_argument("--holes", help="Comma-separated zero-based addresses")
    p.add_argument(
        "--packet", action="store_true", help="Also export both visual streams as EquiSymbol packets"
    )
    p.add_argument(
        "--read",
        action="store_true",
        help="Suggest names from the saved pixels using the optional page checkpoint",
    )
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--composed", action="store_true")
    p.add_argument("--illustrated", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--output", type=Path, required=True)
    return p


def main():
    p = parse()
    try:
        info = run(p.parse_args())
    except (ValueError, OSError) as e:
        p.error(str(e))
    print(json.dumps(info, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
