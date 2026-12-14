"""Fill specified gaps once and keep the raw ink alongside an optional clean print."""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .fill_glyphs import receive, encode, speech
from .stream_printed_fill import PairedFill
from . import stream_page_fill as fill


def run(args):
    import cv2

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    target = args.output
    if target.exists() or target.is_symlink():
        raise FileExistsError("Choose a fresh directory")
    if not 0 <= args.threshold <= 1:
        raise ValueError("Use a name threshold from zero to one")
    joint = None
    if not args.pictures_only:
        from .stream_selection_base import lexicon

        _, joint = lexicon()
    original, positions = receive(joint, args)
    if not positions:
        raise ValueError("Specify the missing positions")
    trial = PairedFill.load(args.release, device=args.device)
    result = trial.render(original, positions)
    info = dict(
        version=1,
        page_replay=fill.RELEASE,
        comparison=args.release,
        raw_weights=trial.artist.weights,
        mode=trial.printer.model.mode,
        positions=positions,
        cells=len(original),
        original=original.fingerprint,
        image_log_probabilities=result.selection.logp,
        views={},
    )
    del trial
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        output = Path(tmp) / "pair"
        output.mkdir()
        for method, draw in (("raw", result.raw), ("printed", result.printed)):
            folder = output / method
            folder.mkdir()
            ink = folder / "ink.png"
            ink.write_bytes(draw.marks)
            page = draw.apply(original)
            if page.take(positions) != fill.page_of(ink.read_bytes()):
                raise ArithmeticError("Printed cells did not round trip")
            encode(folder / "answer", page, joint)
            info["views"][method] = dict(visual=page.fingerprint, marks=sha256(draw.marks).hexdigest())
        if not args.pictures_only:
            reader = fill.Interpreter.load(device=args.device)
            if reader.weights != info["raw_weights"]:
                raise ValueError("Reader and writer have different sources")
            for method, details in info["views"].items():
                # There is no answer key, gap index or page hidden behind this call.
                view = reader.read((output / method / "ink.png").read_bytes())
                details["reading"] = speech(view, args.threshold)
                if details["reading"]["input_sha256"] != details["marks"]:
                    raise ArithmeticError("Misdirected readback")
        info["files"] = {
            str(f.relative_to(output)): sha256(f.read_bytes()).hexdigest()
            for f in sorted(output.rglob("*"))
            if f.is_file()
        }
        (output / "result.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
        output.rename(target)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--text")
    g.add_argument("--stream", type=Path)
    g.add_argument("--frames", type=Path, nargs="+")
    g.add_argument("--scan", type=Path)
    h = p.add_mutually_exclusive_group(required=True)
    h.add_argument("--marker", help="One typed symbol marking each missing position")
    h.add_argument("--holes", help="Comma-separated zero-based indices in drawing order")
    p.add_argument("--composed", action="store_true", help="Shape typed text into clusters")
    p.add_argument("--illustrated", action="store_true", help="Detect illustrations in a scan")
    p.add_argument(
        "--pictures-only", action="store_true", help="Omit all spelling decisions and packets"
    )
    p.add_argument(
        "--threshold", type=float, default=0.8, help="Suppress lower scoring name suggestions"
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--release", required=True, help="SHA-256 of the qualifying comparison")
    p.add_argument("--output", type=Path, required=True)
    try:
        report = run(p.parse_args())
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
