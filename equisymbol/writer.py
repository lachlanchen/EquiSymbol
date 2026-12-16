"""Write a strip of ink from an installed camera and a pinned visual checkpoint.

Use --history to continue a saved strip, --through to truncate by decisions
and --edit or --edit-mark to replace cells before feeding back the pictures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from radial.stream_ink_sheet import sheet, unpack
from .stream import Append, compose
from .vision import save


def load(weights, sha256, *, projection=None, device="cpu", layer=None, pages=None):
    """A reader, masked predictor and writer using one installed camera.

    The continuous writer requires the released spelling projection.
    With a categorical checkpoint, omit it for unique exact readings only.
    """
    from radial.ilm.checkpoint import CheckpointPen
    from .continuation import Continuation

    return Continuation(
        CheckpointPen(weights, sha256, device=device, projection=projection),
        device=device,
        layer=layer,
        pages=pages,
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--weights", required=True, type=Path, help="writer.safetensors")
    p.add_argument("--sha256", required=True, help="published SHA-256 of these weight bytes")
    p.add_argument(
        "--projection",
        type=Path,
        help="optional projection.safetensors, required with the continuous pen",
    )
    for field in ("question", "source"):
        for kind in ("", "-tokens", "-ink", "-image", "-mark"):
            p.add_argument("--" + field + kind, dest=field, action=Append)
    p.add_argument("--history", type=Path, help="prior output folder")
    p.add_argument("--through", type=int, help="number of decisions to keep from --history")
    p.add_argument("--edit", action="append", default=[], help="cell=character in the prior reply")
    p.add_argument("--edit-mark", action="append", default=[], help="cell=image file in the prior reply")
    p.add_argument("--maximum", type=int, default=192, help="new decisions including stop")
    p.add_argument("--uncached", action="store_true")
    p.add_argument("--pictures-only", action="store_true", help="disable all output readings")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--output", type=Path, required=True, help="new private directory for the result")
    return p


def publish(folder, pipe, result, prior, *, pictures_only=False, cache=True):
    """Save a self-contained preview and independently importable ink and event sheets."""
    from .ink_view import inspect_ink
    from .feedback import readback

    reply = result.reply
    full = prior.extend(reply)
    files = full.files()

    def record(tag, folio):
        if len(folio):
            raw = sheet(folio)
            if unpack(raw) != folio:
                raise ArithmeticError("Picture round-trip failed")
            files[tag + ".html"] = raw
        return dict(cells=len(folio), fingerprint=folio.fingerprint)

    if reply.trace["weights"] != pipe.writer.digest:
        raise ValueError("Mismatched writer digest")
    if pictures_only != (reply.trace["readback"] == "none"):
        raise ValueError("Unexpected readback mode")
    summary = dict(
        writer=reply.trace["renderer"],
        weights=reply.trace["weights"],
        parameters=pipe.writer.parameters,
        cached=cache,
        stop=reply.stop,
        feedback=reply.trace["feedback"],
        readback=reply.trace["readback"],
        question=record("question", result.question.working.visual),
        source=record("source", result.source.working.visual) if result.source is not None else None,
        prior=dict(events=len(prior.events), **record("prior", prior.visual)),
        suffix=dict(
            boundaries=reply.trace["boundaries"],
            origins=[c.record() for c in result.citations],
            **record("answer", reply.visual),
        ),
        history=full.visual.fingerprint,
    )
    if not pictures_only:
        exact = result.spelling()
        labels = dict(exact=exact.text, cells=exact.cells, holes=exact.holes, token_ids=exact.tokens())
        if "reading" in reply.trace:
            labels.update(interpreted=readback(reply, minimum=0), confident=readback(reply, minimum=0.8))
        summary["suffix"]["readings"] = labels
    files["index.html"] = inspect_ink(result, prior, summary)
    summary["files"] = {k: hashlib.sha256(v).hexdigest() for k, v in sorted(files.items())}
    save(folder, summary, files)
    return summary


def run(args):
    if not args.question or args.output.exists() or args.output.is_symlink():
        raise ValueError("Provide a nonempty question and a new output directory")
    if args.history is None and (args.through is not None or args.edit or args.edit_mark):
        raise ValueError("Provide --history when changing the prior reply")
    if not 1 <= args.maximum <= 2048:
        raise ValueError("Allow one to 2048 decisions")
    import torch
    from .continue_ink import edit

    if args.device == "cpu":
        torch.set_num_threads(1)
    pipe = load(args.weights, args.sha256, device=args.device, projection=args.projection)
    prior = edit(pipe, args)
    q = compose(pipe, args.question, None)
    p = compose(pipe, args.source, None)
    answer = pipe.write(
        q,
        p,
        history=prior,
        maximum=args.maximum,
        pictures_only=args.pictures_only,
        cache=not args.uncached,
    )
    return publish(
        args.output, pipe, answer, prior, pictures_only=args.pictures_only, cache=not args.uncached
    )


def main(argv=None):
    p = parser()
    try:
        report = run(p.parse_args(argv))
    except (OSError, ValueError, TypeError) as exc:
        p.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
