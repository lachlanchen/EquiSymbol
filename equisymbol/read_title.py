"""Read a pictured dictionary question with or without changing the title law.

The optional family model never receives a transcript or a list of answers.
Output includes the source pixels, selected positions and a separate marked copy.
"""

from __future__ import annotations
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
from PIL import ImageDraw
import torch
from radial.stream_folio import png
from . import ask_form, quote_visually as source
from .visual_dialogue import (
    ink,
    reading,
    unavailable_forms as missing,
    visual_binding as v,
)

MODEL = source.volume.BASE / "models/glyph-stream/visual-binding/population.safetensors"


def load(optics, mode="replace"):
    from .binding_release import BINARY

    return v.Reader.load(optics, MODEL, BINARY, mode)


def marked(picture, opening):
    """Mark the centres in a separate copy. Never feed this image to the reader."""
    clean = picture.convert("RGB")
    d = ImageDraw.Draw(clean)
    for x, y in opening.centres:
        d.ellipse((x - 10, y - 15, x + 10, y + 15), outline=(199, 61, 20), width=2)
    return clean


@dataclass(frozen=True)
class Seen:
    item: v.output.Answer
    selector: torch.nn.Module
    key: str

    def answer(self, book, picture):
        if ink.visual_hash(picture) != self.key:
            raise ValueError("The question changed after choosing a title")
        return self.item


def choose(reader, book, stream):
    """Estimate the subject exactly once and hold the chosen answer during serialization."""
    pic = stream.picture()
    openings, audit = reader.locate(pic)
    op = openings[reader.mode]
    table = v.output.table_for(book, op.title)
    if table is None:
        answer = v.output.Answer(op, None, v.output.Decision(), None)
    else:
        sheet = v.output.Sheet.print(table)
        action = v.output.find(reader.selector, pic, sheet.picture)
        answer = v.output.Answer(op, sheet, action, action.emit(sheet.channel))
    at = ink.visual_hash(pic)
    diagnostic = dict(
        request=at,
        method=reader.mode,
        location=op.selected,
        centres=op.centres,
        evidence=None
        if audit is None
        else {k: u for k, u in audit.items() if k not in ("labels", "roles")},
    )
    return Seen(answer, reader.selector, at), diagnostic


def read(reader, book, question, *, inventory=None):
    """Read a text, an input stream or encoded image bytes."""
    if not isinstance(question, reading.Input):
        det = (
            source.layout.detector(path=source.ROOT / source.FILES[2])
            if isinstance(question, bytes)
            else None
        )
        question = reading.take(question, detector=det)
    at, meta = choose(reader, book, question)
    if inventory is not None:
        result = ask_form.Reader(at, book, inventory).read(question, "strongest")
    else:
        result = source.ask(at, book, question)
    if result.record["request"] != meta["request"]:
        raise ValueError("Reply address mismatch")
    overlay = png(marked(question.picture(), at.item.opening))
    return result, overlay, meta


def main(argv=None):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    q = p.add_mutually_exclusive_group(required=True)
    for channel in ("text", "image", "tokens", "glyphs", "layout"):
        q.add_argument("--" + channel)
    p.add_argument(
        "--mode", choices=v.MODES, default="replace", help="Title model under test"
    )
    c = p.add_mutually_exclusive_group()
    c.add_argument(
        "--book", type=Path, help="Local book with labels and image or text fields"
    )
    c.add_argument("--edition", choices=("commons", "fit"), default="commons")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    kind = next(
        k
        for k in ("text", "image", "tokens", "glyphs", "layout")
        if getattr(a, k) is not None
    )
    stream = source.input_stream(kind, getattr(a, kind))
    handle, names = source.context(a.edition, a.book)
    with handle as book:
        open_edition = a.edition == "commons" and a.book is None
        net = source.load(
            full=a.edition == "fit", names=book.entries if open_edition else names
        )
        reader = load(net, a.mode)
        response, overlay, choice = read(
            reader,
            book,
            stream,
            inventory=missing.reference() if open_edition else None,
        )
    if open_edition:
        response.write(a.out)
    else:
        source.save(response, a.out)
    (a.out / "selection.png").write_bytes(overlay)
    (a.out / "title.json").write_text(
        json.dumps(choice, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            dict(status=response.record["status"], output=str(a.out)),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
