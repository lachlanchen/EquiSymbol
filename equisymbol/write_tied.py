"""Write glyphs with one checkpoint. Every input fragment is converted to ink.

Use --question-image for a page with automatic cuts or --question-mark for
one indivisible image. Repeat flags in reading order. Use --source for a
second visual field. No text input to the network, prompt routing or lookup.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import torch

from radial import stream_symbols as codes
from radial.ilm.language import Lens
from radial.stream_ink_sheet import sheet, unpack
from . import stream
from .continuation import History
from .field import Pages, view
from .tied_language import TiedWriting, OPTICS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / ".local/stream-v1"
HERE = DATA / "tied-writing"
CAMERA = ROOT / "evidence/stream-v1/visual-features/joint.safetensors"
CACHE = DATA / "visual-language/optical.bin"


def parser():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--writer", type=Path, default=HERE / "trained/writer.safetensors")
    cli.add_argument("--sha256", required=True, help="expected writer file digest")
    cli.add_argument("--perception", type=Path, default=HERE / "optics.safetensors")
    cli.add_argument("--camera", type=Path, default=CAMERA)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--cache", type=Path, help="precomputed CPU optical measurements")
    cli.add_argument("--maximum", type=int, default=192, help="decisions including the stop")
    for which in ("question", "source"):
        for flag, desc in (
            ("", "text"),
            ("-image", "uncut PNG or JPEG"),
            ("-mark", "a single picture"),
            ("-tokens", "native token IDs as JSON"),
            ("-walsh", "binary EquiSymbol packet"),
            ("-ink", "previously exposed glyph stream (.html)"),
            ("-frames", "numbered PNG frames in a JSON list"),
        ):
            cli.add_argument(
                "--" + which + flag, dest=which, action=stream.Append, metavar="PART", help=desc
            )
    cli.add_argument("--history", type=Path, help="previous response directory")
    cli.add_argument("--through", type=int, help="keep the first N events of that history")
    cli.add_argument(
        "--replace",
        action="append",
        default=[],
        metavar="FIELD.N=MARK",
        help="optional working edit in question, source or history, zero-based. Use @filename for an image",
    )
    cli.add_argument(
        "--pictures-only", action="store_true", help="disconnect the optional spelling projection"
    )
    cli.add_argument(
        "--codes", action="store_true", help="also save a Walsh packet for a complete reading"
    )
    cli.add_argument("--output", type=Path, required=True, help="new directory")
    return cli


def restore(args):
    return TiedWriting.load(
        args.writer,
        args.sha256,
        args.perception,
        OPTICS,
        args.camera,
        device=args.device,
        optical_table=args.cache
        if args.cache is not None
        else (CACHE if args.device == "cpu" and CACHE.is_file() else None),
    )


def prepare(model, args):
    if not args.question:
        raise ValueError("Supply at least one question fragment")
    if args.pictures_only and args.codes:
        raise ValueError("Coding the optional reading requires spelling")
    if not 1 <= args.maximum <= 2048:
        raise ValueError("Use 1 to 2048 decisions")
    history = History.load(args.history) if args.history else History()
    if args.through is not None:
        if not args.history:
            raise ValueError("Select a history before truncating it")
        history = history.through(args.through)
    if len(history.events) + args.maximum > 2048:
        raise ValueError("Combined writing history and decisions exceed 2048")

    def present(parts):
        if not parts:
            return None
        if len(parts) > 256:
            raise ValueError("Supply at most 256 fragments per field")
        return model.prepare(*(view(x) for x in parts))

    fields = dict(question=present(args.question), source=present(args.source), history=history)
    seen = set()
    for edit in args.replace:
        address, equals, symbol = edit.partition("=")
        key, dot, pos = address.partition(".")
        if (
            not equals
            or not dot
            or key not in fields
            or fields[key] is None
            or not pos.isdecimal()
            or not symbol
        ):
            raise ValueError("Enter an available field, zero-based position and one replacement")
        idx = int(pos)
        if (key, idx) in seen:
            raise ValueError("Duplicate edit")
        seen.add((key, idx))
        if symbol.startswith("@"):
            mark = stream.decode("mark", symbol[1:])
        else:
            patch = model.prepare(symbol)
            if len(patch) != 1:
                raise ValueError("Only one cell can replace an observation")
            mark = patch.working.cells[0]
        fields[key] = fields[key].replace(idx, mark)
    return fields


def deposit(pages, name, tape):
    info = pages.add(name, tape)
    if len(tape):
        member = name + ".html"
        raw = sheet(tape)
        if unpack(raw) != tape.strip_labels():
            raise ArithmeticError("Glyph sheet changed the physical reply")
        pages.files[member] = raw
        info["ink"] = member
    return info


def panel(pages, name, scene):
    if scene is None:
        return None
    original = scene.original.visual
    working = scene.working.visual
    source = deposit(pages, name + "-observed", original)
    shown = source if original == working else deposit(pages, name, working)
    return dict(
        original=source,
        working=shown,
        regions=scene.original.doc.index,
        decisions=[None if h is None else asdict(h) for h in scene.hits],
    )


def archive(pages, fields, result, *, spell=True, walsh=False):
    """Save the untouched response before consulting any character names."""
    y = result.reply
    q = result.question
    p = result.source
    if q is not fields["question"] or p is not fields["source"]:
        raise ValueError("Reply belongs to different input scenes")
    prior = fields["history"]
    receipt = dict(
        question=panel(pages, "question", q),
        source=panel(pages, "source", p),
        feedback=deposit(pages, "prefix", prior.visual),
        prefix_events=prior.events,
        stop=y.stop,
        lookup=y.trace["lookup"],
        actions=y.trace["events"],
        boundaries=y.trace["boundaries"],
        answer=deposit(pages, "answer", y.visual),
    )
    cited = result.evidence
    receipt["evidence"] = receipt["answer"] if y.visual == cited else deposit(pages, "evidence", cited)
    receipt["citations"] = [
        dict(**c.record(), step=y.origin[j]["step"], address=result.locate(j))
        for j, c in enumerate(result.citations)
    ]
    if len(prior.visual) + len(y.visual) <= 4096:
        pages.files.update(prior.extend(y).files())
        receipt["continuation"] = "history.json"
    else:
        receipt["continuation"] = None
    if spell:
        lens = result.spelling()
        # A missing mark remains in the picture. Never drop it to produce text.
        suggest = y.trace["reading"]
        labels = Lens(
            tuple(
                x if x is not None else a if p is not None and p >= 0.8 else None
                for x, a, p in zip(lens.cells, suggest.names, suggest.probabilities, strict=True)
            )
        )
        receipt["spelling"] = dict(
            known=lens.cells, learned=asdict(suggest), **pages.tokens("answer", labels, False)
        )
        if walsh:
            reading = receipt["spelling"]
            ids = reading["tokens"]
            if ids and len(ids) <= codes.CAP:
                packet = codes.encode(ids)
                if codes.decode(packet).ids != tuple(ids):
                    raise ArithmeticError("Inconsistent EquiSymbol packet")
                pages.files["answer.walsh"] = packet
                reading.update(field="answer.walsh", alphabet=codes.CODE)
            else:
                reading["field"] = None
                reading["reason"] = "more_than_1024_ids" if ids else "absent_or_incomplete_spelling"
    return receipt


def run(model, args):
    """Process a single request on the caller's model, retaining the source shapes."""
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    t = perf_counter()
    fields = prepare(model, args)
    ready = perf_counter()
    answer = model(
        fields["question"],
        source=fields["source"],
        history=fields["history"],
        maximum=args.maximum,
        pictures_only=args.pictures_only,
    )
    elapsed = perf_counter() - t
    pages = Pages()
    report = archive(pages, fields, answer, spell=not args.pictures_only, walsh=args.codes)
    report.update(
        model=model.inventory(), seconds=elapsed, prepare_seconds=ready - t, maximum=args.maximum
    )
    pages.commit(args.output, report)
    return report


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if not args.question:
        cli.error("Supply at least one question fragment")
    if args.output.exists() or args.output.is_symlink():
        cli.error("Use a new output directory")
    if args.device == "cpu":
        torch.set_num_threads(1)
    try:
        report = run(restore(args), args)
    except (ValueError, TypeError, OSError) as e:
        cli.error(str(e))
    print(
        json.dumps(
            dict(
                stop=report["stop"],
                count=report["answer"]["count"],
                ink=report["answer"].get("ink"),
                text=report.get("spelling", {}).get("text"),
                directory=str(args.output),
            ),
            ensure_ascii=False,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
