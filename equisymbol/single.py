"""Read, cover, write or save the glyphs of a page with one visual model."""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path

from radial.stream_ink_sheet import InvalidPage, sheet, unpack
from radial.stream_folio import Folio
from .stream import Append, compose
from .vision import save
from .visual_system import VisualSystem
from .ilm import record


def load(directory=None, checksum=None, *, device="cpu"):
    """Use the built-in state, or a model directory with its external digest."""
    if directory is None:
        if checksum is not None:
            raise ValueError("Supply the corresponding external model directory")
        folder = Path(__file__).resolve().parents[1]
        manifest = folder / "system.json"
        if not manifest.is_file():
            raise ValueError("Use the offline folder or supply --model and --checksum")
        index = json.loads(manifest.read_bytes())
        directory = folder / "model"
        checksum = index["model"]
    if not checksum:
        raise ValueError("Supply the model.json SHA-256")
    return VisualSystem.load(directory, checksum, device=device)


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("task", choices=("stream", "read", "complete", "write"))
    p.add_argument("--model", type=Path, help="explicit model directory instead of the installed state")
    p.add_argument("--checksum", help="SHA-256 of the explicit model.json")
    for field in ("question", "source"):
        for tag, desc in (
            ("", "text"),
            ("-tokens", "native IDs as a JSON array"),
            ("-mark", "one uncoded mark"),
            ("-image", "uncropped page"),
            ("-ink", "previously saved glyph sheet"),
        ):
            p.add_argument("--" + field + tag, action=Append, dest=field, help=desc)
    p.add_argument("--maximum", type=int, default=128, help="maximum writing decisions, including stop")
    p.add_argument("--history", type=Path, help="continue a saved writing history")
    p.add_argument("--hide", type=int, action="append", help="cover a zero-based source position")
    p.add_argument("--pictures-only", action="store_true", help="skip the optional spelling")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    p.add_argument("--output", type=Path, required=True, help="new output directory")
    return p


def sheets(folio):
    try:
        wire = sheet(folio)
    except InvalidPage:
        if len(folio) <= 1:
            raise
        mid = len(folio) // 2
        yield from sheets(Folio(folio.cells[:mid]))
        yield from sheets(Folio(folio.cells[mid:]))
        return
    if unpack(wire) != folio:
        raise ArithmeticError("A mark changed in transit")
    yield folio, wire


def stream(model, args):
    if args.question or args.hide or args.history:
        raise ValueError("Use stream with just a source")
    scene = compose(model, args.source, None)
    if scene is None or not len(scene):
        raise ValueError("Supply a nonempty source")
    meta = dict(task="stream", count=len(scene), model=model.inventory())
    files = {}
    for name, tape in (("original", scene.original), ("working", scene.working)):
        parts = []
        frame = 0
        for segment in tape.segments(2048):
            for part, encoded in sheets(segment.strip_labels()):
                slot = len(parts) + 1
                key = name + ("-" + str(slot) if slot > 1 else "") + ".html"
                parts.append(dict(sheet=key, cells=len(part), sha256=part.fingerprint))
                files[key] = encoded
                for image in part.pages():
                    frame += 1
                    files[f"{name}-{frame}.png"] = image
        meta[name] = parts
    meta["boxes"] = [
        dict(start=step["start"], boxes=step["boxes"])
        for step in scene.original.doc.index
        if step.get("boxes")
    ]
    if not args.pictures_only:
        meta["spelling"] = [
            dict(text=view.text, log_probability=view.logp)
            for view in (model.posterior(seg).map() for seg in scene.working.segments(2048))
        ]
    meta["files"] = {key: sha256(v).hexdigest() for key, v in files.items()}
    save(args.output, meta, files)
    return meta


def run(model, args):
    if args.task == "stream":
        return stream(model, args)
    return record(model, args)


def main(argv=None):
    import torch

    cli = parser()
    args = cli.parse_args(argv)
    if args.device == "cpu":
        torch.set_num_threads(1)
    try:
        with torch.inference_mode():
            model = load(args.model, args.checksum, device=args.device)
            result = run(model, args)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except (ValueError, TypeError, OSError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
