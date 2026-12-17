"""Find evidence on a printed page using a second uncut image as the question."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
from . import printed_pairs as eyes
from .field import Pages
from .phrase_system import System


def read(path):
    """Return original encoded bytes. Neither filename nor a declared font goes to the reader."""
    with Path(path).open("rb") as f:
        data = f.read((24 << 20) + 1)
    if not 0 < len(data) <= 24 << 20:
        raise ValueError("Use one image of at most 24 MiB per input")
    return data


def view(key, camera, raw, archive):
    ink = camera.stream()
    working = camera.stream(proposed=True)
    field = camera.field
    source = archive.add(key + "-observed", ink)
    return dict(
        sha256=sha256(raw).hexdigest(),
        size=list(field.original.size),
        boxes=field.boxes.tolist(),
        confidence=field.confidence.tolist(),
        observed=source,
        working=source if ink.cells == working.cells else archive.add(key + "-working", working),
    )


@torch.inference_mode()
def examine(model, question, page, *, mode, spell=False, codes=False):
    """Produce two glyph streams, a selected interval and its untouched evidence.

    Both routes measure every site in both photographs with the same camera.
    Point fixes the modal question marks for agreement. Paired carries both laws.
    """
    if mode not in ("point", "paired"):
        raise ValueError("Choose point or paired")
    if not isinstance(question, bytes) or not isinstance(page, bytes):
        raise TypeError("Supply uncut image bytes")
    t = perf_counter()
    state = eyes.pair(model, question, page, fixed=mode == "point")
    reply = state.answer()
    letters = reply.spelling() if spell or codes else None
    elapsed = perf_counter() - t
    archive = Pages()
    info = dict(
        method=mode,
        parameters=model.inventory()["total"],
        response_seconds=elapsed,
        question=view("question", state.question, question, archive),
        page=view("page", state.page, page, archive),
    )
    a, b = reply.left, reply.right
    selected = state.page.field.boxes[a:b].tolist()
    original = state.page.stream().cells[a:b]
    if (
        original != reply.evidence.cells
        or state.page.stream(proposed=True).cells[a:b] != reply.visual.cells
    ):
        raise ArithmeticError("Answer does not reproduce the indicated region")
    info["answer"] = dict(
        start=a,
        end=b,
        boxes=selected,
        mass=reply.probability,
        observed=archive.add("evidence", reply.evidence),
        working=archive.add("answer", reply.visual),
        spelling=None if letters is None else archive.tokens("answer", letters, codes),
    )
    if state.estimates is not None:
        widths = state.estimates.widths()
        info["agreement_widths"] = dict(
            n=len(widths), mean=float(widths.mean()), maximum=float(widths.max())
        )
    return archive, info


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("question", type=Path)
    cli.add_argument("page", type=Path)
    cli.add_argument(
        "--mode",
        choices=("point", "paired"),
        required=True,
        help="How to estimate agreement between photographed runs",
    )
    cli.add_argument("--manifest", required=True, type=Path)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--device", default="cpu", choices=("cpu", "cuda:0"))
    cli.add_argument("--output", required=True, type=Path, help="A new local directory")
    cli.add_argument("--spell", action="store_true", help="Try reading the selected ink as characters")
    cli.add_argument(
        "--codes", action="store_true", help="Also export a Walsh packet when every mark has a name"
    )
    args = cli.parse_args(argv)
    if args.output.exists():
        cli.error("Output already exists")
    question, page = read(args.question), read(args.page)
    torch.set_num_threads(1)
    model = System.load(args.manifest, args.sha256, device=args.device)
    archive, report = examine(model, question, page, mode=args.mode, spell=args.spell, codes=args.codes)
    report["manifest"] = args.sha256
    archive.commit(args.output, report)
    out = report["answer"]
    print(
        json.dumps(
            dict(
                result=str(args.output / "result.json"),
                start=out["start"],
                end=out["end"],
                text=(out["spelling"] or {}).get("text"),
                ink=out["working"]["preview"],
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
