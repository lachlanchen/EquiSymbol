"""Fill gaps directly on a sequence of glyphs. Optionally read a saved sheet back.

For --text, use --marker □ to locate missing cells in the typed source. On any
input, --holes 2,5,9 selects three positions (zero-based). Without holes the
model redraws the visible marks, keeping the original page in a separate file.
Only --read-sheet reopens an edited model output for a new spelling decision.
"""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .stream_folio import Folio
from .stream_ink_sheet import unpack, sheet
from . import stream_page_fill as fill


def receive(joint, options):
    # Alphabet access is needed only for text rendered in the native alphabet
    # or for a serialized code stream. Photos have their own extraction model.
    def codec():
        if joint is None:
            from .stream_selection_base import lexicon

            return lexicon()[1]
        return joint

    text = options.text
    holes = options.holes
    if options.marker is not None and (text is None or len(options.marker) != 1):
        raise ValueError("A marker requires typed input and one scalar")
    if options.composed and text is None:
        raise ValueError("Only typed text has a composition step")
    if options.scan is None and options.illustrated:
        raise ValueError("Enable illustration detection only on a scan")
    positions = []
    if text is not None:
        if not 1 <= len(text) <= fill.MAXIMUM:
            raise ValueError("Type between 1 and 4096 scalar positions")
        if options.marker is not None:
            positions = [i for i, c in enumerate(text) if c == options.marker]
            if not positions:
                raise ValueError("The requested gap marker does not occur")
        if options.composed:
            from .stream_shaping import Shaper

            obj = Shaper()(text)
            page = obj.cells
            slots = [obj.locate(i, i + 1) for i in positions]
            if None in slots:
                raise ValueError("A marker is part of a larger printed shape")
            positions = [a[0] for a in slots]
        else:
            page = codec().alphabet.spelling.render(text.encode())
            if len(page) != len(text):
                raise ArithmeticError("Typed source address mismatch")
    elif options.scan is not None:
        from .stream_open_print import OpenPrint

        observer = OpenPrint.load(device=options.device, illustrated=options.illustrated)
        snapshot = observer.observe(read(options.scan, 24))
        page = snapshot.view(regions=options.illustrated).visual
    elif options.stream is not None:
        from .stream_exchange import loads

        data = read(options.stream, 64)
        if data.startswith(b"<"):
            page = unpack(data)
        else:
            symbols = codec()
            page = symbols.read(loads(data, symbols)).cells
    else:
        if (
            not 1 <= len(options.frames) <= 256
            or sum(f.stat().st_size for f in options.frames) > 64 << 20
        ):
            raise ValueError("Too many frames")
        page = Folio.join([read(f, 64) for f in options.frames])
    if holes is not None:
        positions = [int(k) for k in holes.split(",")]
    if not 1 <= len(page) <= fill.MAXIMUM:
        raise ValueError("Use up to 4096 glyphs")
    return page.strip_labels(), fill.validate(positions, len(page))


def read(path, mb):
    with path.open("rb") as f:
        raw = f.read((mb << 20) + 1)
    if not 0 < len(raw) <= mb << 20:
        raise ValueError(f"Expected a nonempty file up to {mb} MiB")
    return raw


def encode(path, canvas, joint=None):
    html = sheet(canvas)
    if unpack(html) != canvas.strip_labels():
        raise ArithmeticError("Visual export failed")
    path.with_suffix(".html").write_bytes(html)
    frames = []
    for i, frame in enumerate(canvas.pages(columns=16)):
        path.with_name(path.name + f"-{i:03d}.png").write_bytes(frame)
        frames.append(frame)
    if Folio.join(frames) != canvas.strip_labels():
        raise ArithmeticError("A visible mark changed")
    if joint is not None:
        from .stream_exchange import dumps, loads

        wire = dumps(joint.encode(canvas))
        if joint.read(loads(wire, joint)).cells.strip_labels() != canvas.strip_labels():
            raise ArithmeticError("A cell changed via the packet")
        path.with_suffix(".eqg").write_bytes(wire)


def speech(result, threshold):
    proposed = result.suggestions(threshold)
    return dict(
        name_if_available=list(proposed),
        log_probabilities=result.logp,
        threshold=threshold,
        declined=sum(s is None for s in proposed),
        preview="".join(x if x is not None else "\ufffc" for x in proposed),
        input_sha256=result.image,
    )


def run(args):
    torch.set_num_threads(1)
    target = args.output
    if target.exists() or target.is_symlink():
        raise FileExistsError("Choose a new output directory")
    if not 0 <= args.threshold <= 1:
        raise ValueError("Optical confidence must be between 0 and 1")
    if args.read_sheet and (
        args.pictures_only or args.holes or args.marker or args.illustrated or args.composed
    ):
        raise ValueError("Readback consumes a stamp sheet alone")
    pin = args.replay
    if not pin:
        raise ValueError("An authenticated terminal page replay is required")
    meta = dict(version=1, replay=pin, device=args.device)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as scratch:
        out = Path(scratch) / "reply"
        out.mkdir()
        marks = out / "ink.png"
        if args.read_sheet is not None:
            marks.write_bytes(read(args.read_sheet, 3))
            meta.update(kind="readback", marks=len(fill.read_sheet(marks.read_bytes())))
        else:
            import cv2

            cv2.setNumThreads(1)
            joint = None
            if not args.pictures_only:
                from .stream_selection_base import lexicon

                _, joint = lexicon()
            page, missing = receive(joint, args)
            artist = fill.Restorer.load(pin, device=args.device, file=args.weights)
            redraw = not missing
            targets = tuple(range(len(page))) if redraw else missing
            drawing = artist.render(page, missing, sites=targets)
            # This file is the only data path into the optional spelling head.
            marks.write_bytes(drawing.marks)
            view = drawing.apply(page)
            if view.take(targets) != fill.page_of(marks.read_bytes()):
                raise ArithmeticError("Returned drawings disagree with the PNG")
            encode(out / "answer", view, joint)
            if redraw:
                encode(out / "original", page, joint)
            meta.update(
                kind="visible" if redraw else "restored",
                marks=len(targets),
                cells=len(page),
                positions=targets,
                visual=view.fingerprint,
                weights=artist.weights,
            )
            del artist
        if not args.pictures_only:
            decoder = fill.Interpreter.load(pin, device=args.device, file=args.weights)
            result = decoder.read(marks.read_bytes())
            if meta.get("weights", decoder.weights) != decoder.weights:
                raise ArithmeticError("Two different checkpoints were used")
            meta.update(weights=decoder.weights, reading=speech(result, args.threshold))
        meta["files"] = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}
        (out / "result.json").write_text(
            json.dumps(meta, ensure_ascii=True, indent=2, allow_nan=False) + "\n"
        )
        out.rename(target)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--text")
    g.add_argument("--frames", type=Path, nargs="+")
    g.add_argument("--stream", type=Path)
    g.add_argument("--scan", type=Path)
    g.add_argument("--read-sheet", type=Path, help="Interpreter only. Use ink.png or a greyscale edit.")
    h = p.add_mutually_exclusive_group()
    h.add_argument("--holes", help="Comma-separated zero-based positions")
    h.add_argument("--marker", help="One scalar marking the gaps in --text")
    p.add_argument("--composed", action="store_true", help="Shape typed text with Pango")
    p.add_argument("--illustrated", action="store_true", help="Detect inserted image regions")
    p.add_argument("--pictures-only", action="store_true", help="Skip spelling and EQG export")
    p.add_argument("--threshold", type=float, default=0.0, help="Optional score cutoff for name display")
    p.add_argument("--replay", default=fill.RELEASE, help="SHA-256 of the terminal verification receipt")
    p.add_argument("--weights", type=Path, help="Checked weights anywhere within this checkout")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    try:
        report = run(p.parse_args())
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(report, ensure_ascii=True, allow_nan=False))


if __name__ == "__main__":
    main()
