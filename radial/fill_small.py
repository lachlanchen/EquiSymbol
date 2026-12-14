"""Restore glyphs in a text, photograph, edited page or EQG packet with a compact page model.

Example: python -m radial.fill_small --text '山高水□' --marker □ --output drawings
The --read-sheet path accepts a modified ink.png with no access to a source page.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import torch

from . import fill_glyphs as io
from . import stream_small_canvas as model
from .stream_selection_base import lexicon, file_hash


def run(args):
    torch.set_num_threads(1)
    where = args.output
    if where.is_symlink() or where.exists():
        raise FileExistsError("Use a new output folder")
    if not 0 <= args.threshold <= 1:
        raise ValueError("Specify a threshold in [0,1]")
    where.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=where.parent) as tmp:
        dst = Path(tmp) / "result"
        dst.mkdir()
        stamps = dst / "ink.png"
        if args.read_sheet:
            if any(
                [
                    args.pictures_only,
                    args.holes is not None,
                    args.marker is not None,
                    args.composed,
                    args.illustrated,
                    args.arm is not None,
                ]
            ):
                raise ValueError("Read an edited sheet separately")
            stamps.write_bytes(io.read(args.read_sheet, 8))
            info = dict(operation="interpret")
        else:
            arm = args.arm or "shift"
            joint = None if args.pictures_only else lexicon()[1]
            page, sites = io.receive(joint, args)
            painter = model.Restorer.load(arm, device=args.device)
            selected = sites or tuple(range(len(page)))
            drawing = painter.render(page, sites, sites=selected)
            stamps.write_bytes(drawing.marks)
            answer = drawing.apply(page)
            if model.page.page_of(stamps.read_bytes()) != answer.take(selected):
                raise ArithmeticError("Image readback mismatch")
            io.encode(dst / "answer", answer, joint)
            info = dict(
                operation="fill" if sites else "visible",
                arm=arm,
                field=model.TERMINALS[arm],
                weights=painter.weights,
                input=page.fingerprint,
                output=answer.fingerprint,
                positions=selected,
                cells=len(page),
            )
            del painter
        if not args.pictures_only:
            text = model.interpreter(args.device)
            info.update(
                names=text.weights, reading=io.speech(text.read(stamps.read_bytes()), args.threshold)
            )
        info["files"] = {p.name: file_hash(p) for p in sorted(dst.iterdir())}
        (dst / "result.json").write_text(json.dumps(info, allow_nan=False, indent=2) + "\n")
        dst.rename(where)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--frames", type=Path, nargs="+", help="Framed stream pages, in order")
    src.add_argument("--stream", type=Path, help="Editable HTML or EQG")
    src.add_argument("--text")
    src.add_argument("--scan", type=Path)
    src.add_argument("--read-sheet", type=Path)
    mask = p.add_mutually_exclusive_group()
    mask.add_argument("--holes", help="Comma-separated positions starting from zero")
    mask.add_argument("--marker", help="One character indicating gaps in --text")
    p.add_argument("--arm", choices=model.PRETRAIN)
    p.add_argument("--illustrated", action="store_true", help="Retain illustrations in a scan")
    p.add_argument("--composed", action="store_true", help="Shape typed text with installed fonts")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--pictures-only", action="store_true", help="Omit name readback and packet")
    p.add_argument("--output", type=Path, required=True)
    try:
        result = run(p.parse_args())
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    print(json.dumps(result, ensure_ascii=True, allow_nan=False))


if __name__ == "__main__":
    main()
