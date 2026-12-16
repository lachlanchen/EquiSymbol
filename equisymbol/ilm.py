"""Run one visual language model and preserve the original output glyphs.

read returns a quotation. write produces a new response. complete reconstructs
the requested positions. The three methods share the same input formats.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from radial.stream_ink_sheet import sheet, unpack
from .continuation import History
from .stream import Append, compose
from .vision import save
from .visual_language import VisualLanguage


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("task", choices=["read", "write", "complete"])
    p.add_argument("--bundle", type=Path, help="directory with a released model.json")
    p.add_argument("--bundle-sha256", help="expected SHA-256 of that model.json")
    p.add_argument(
        "--reuse",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="reuse frozen optical measurements of exactly matching glyphs",
    )
    p.add_argument("--camera", choices=["joint", "local"], help="override the installed line reader")
    p.add_argument("--features", type=Path, help="line model for an explicit reader and writer")
    p.add_argument("--features-sha256", help="expected SHA-256 of --features")
    p.add_argument("--reader", type=Path)
    p.add_argument("--reader-sha256")
    p.add_argument("--arm", choices=["direct", "shared", "shifted", "text"])
    p.add_argument("--writer", type=Path)
    p.add_argument("--writer-sha256")
    for field in ("question", "source"):
        for tag, help_text in (
            ("", "text"),
            ("-tokens", "JSON array of native IDs"),
            ("-mark", "a single picture"),
            ("-image", "a whole image"),
            ("-ink", "a saved glyph stream (.html)"),
        ):
            p.add_argument("--" + field + tag, action=Append, dest=field, help=help_text)
    p.add_argument("--hide", type=int, action="append", help="zero-based source index, repeatable")
    p.add_argument("--maximum", type=int, default=128, help="writing decisions including stop")
    p.add_argument("--history", type=Path, help="continue from a previous write directory")
    p.add_argument("--pictures-only", action="store_true", help="omit all optional spelling fields")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--output", required=True, type=Path)
    return p


def record(model, args):
    """Run an already loaded model, publishing the output files atomically."""
    q = compose(model, args.question, None)
    page = compose(model, args.source, None)
    task = args.task
    if task != "complete" and q is None or task != "write" and page is None:
        raise ValueError("Read needs a question and source, write a question, complete a source")
    if (task == "complete") != bool(args.hide) or (args.history and task != "write"):
        raise ValueError("Reserve --hide for completion and --history for writing")
    out = dict(task=task, model=model.inventory())
    files = {}

    def store(name, visual):
        member = dict(cells=len(visual), sha256=visual.fingerprint)
        if len(visual):
            raw = sheet(visual)
            if unpack(raw) != visual.strip_labels():
                raise ArithmeticError("Lossy glyph stream")
            files[name + ".html"] = raw
            for j, picture in enumerate(visual.pages()):
                files[name + (f"-{j+1}" if j else "") + ".png"] = picture
        out[name] = member

    if task == "complete":
        result = (
            model.complete(page, args.hide, pictures_only=args.pictures_only)
            if q is None
            else model.inspect(q, page, args.hide, pictures_only=args.pictures_only)
        )
        out.update(status="completed", sites=list(result.sites))
        store("filled", result.filled)
    else:
        if task == "read":
            result = model.read(q, page)
            out["score"] = result.reply.score
            out["score_scale"] = (
                "interval probability" if len(q) + len(page) <= 960 else "aligned window logit"
            )
        else:
            history = History.load(args.history) if args.history else History()
            result = model.write(
                q, page, maximum=args.maximum, history=history, pictures_only=args.pictures_only
            )
            files.update(history.extend(result.reply).files())
        out.update(
            status=result.status,
            stop=result.reply.stop,
            citations=[c.record() for c in result.citations],
        )
        store("evidence", result.evidence)
        if not args.pictures_only:
            exact = result.spelling()
            out["exact_display"] = dict(
                text=exact.text,
                holes=exact.holes,
                cells=exact.cells,
                native_ids=exact.tokens() if exact.text else None,
            )
    store("answer", result.visual)
    if not args.pictures_only:
        estimate = result.spelling if task == "complete" else model.posterior(result.visual)
        view = estimate.map()
        out["hypothesis"] = dict(
            top=view.text,
            log_probability=view.logp,
            digits=view.digits,
            minimum=0.8,
            cells=estimate.project().cells,
        )
    out["files"] = {k: sha256(v).hexdigest() for k, v in files.items()}
    save(args.output, out, files)
    return out


def restore(args):
    manual = (args.reader, args.reader_sha256, args.writer, args.writer_sha256, args.arm)
    if any(x is not None for x in (*manual, args.features, args.features_sha256)):
        if args.bundle or args.bundle_sha256 or args.camera or args.reuse is not None:
            raise ValueError("Select a bundle or explicit model files")
        if not all(manual):
            raise ValueError("Provide both model paths, checksums and the reader arm")
        if (args.features is None) != (args.features_sha256 is None):
            raise ValueError("Provide both the camera path and checksum")
        model = VisualLanguage.load(*manual[:4], arm=args.arm, device=args.device)
        return model.with_features(args.features, args.features_sha256) if args.features else model
    return VisualLanguage.pretrained(
        device=args.device,
        camera=args.camera,
        directory=args.bundle,
        checksum=args.bundle_sha256,
        reuse=args.reuse,
    )


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.device == "cpu":
        torch.set_num_threads(1)
    try:
        model = restore(args)
        report = record(model, args)
    except (ValueError, OSError, TypeError) as e:
        p.error(str(e))
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
