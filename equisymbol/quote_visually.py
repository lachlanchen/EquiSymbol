"""Ask for a value on a dictionary page. Both the question and reply cross the visual boundary."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import json
import cv2
import numpy as np
import torch

from .visual_dialogue import (
    atlas_book,
    exchange,
    ink,
    layout,
    reading,
    shape_names,
    visual_quotation as quote,
    volume,
)
from radial.stream_folio import Glyph, png

ROOT = volume.BASE / "models/glyph-stream/visual-quotation"
MANIFEST = "weights.json"
SHAPES = volume.BASE / ".local/stream-v1/visual-focus/shapes.npz"
VERIFY_SHAPES = "c3d76dfba3c30e4600d4002869ecbb42bddf323c75ef0044c8ce36c671d7a28a"
FIELD_READER = "92d5d2bb1518f6cf35029045ede0783f892d6b8976306118cfc377fffefeb84d"
FILES = ("subject.safetensors", "selector.safetensors", "layout.safetensors")


def custom(path):
    """An explicitly provided private book. Art paths must be inside its directory."""
    path = Path(path)
    data = json.loads(exchange.raw(path, 8 << 20))
    if not isinstance(data, dict) or not data:
        raise ValueError("Provide a JSON mapping from unique titles to page rows")

    def get(title):
        if title not in data:
            return
        rows = []
        if not 1 <= len(data[title]) <= volume.MAX_COUNT:
            raise ValueError("One to nine rows per page")
        for i, item in enumerate(data[title]):
            label = item["label"]
            if set(item) == {"label", "image"}:
                origin = path.parent.resolve()
                src = (origin / item["image"]).resolve()
                if not src.is_relative_to(origin):
                    raise ValueError("Use an image in the book folder")
                drawn = ink.photo(exchange.raw(src, 16 << 20))
                text = None
            elif set(item) == {"label", "text"}:
                text = item["text"]
                if not 1 <= len(text) <= volume.MAX_BODY:
                    raise ValueError("Supply one short value")
                drawn = volume.strip(text)
            else:
                raise ValueError("Each row needs a label and one image or text value")
            glyph = Glyph.from_image(drawn)
            rows.append(volume.Slot(label, label, glyph, ({"row": i + 1},), text))
        return volume.Table(title, tuple(rows))

    return nullcontext(get), data.keys()


def names_for(heads):
    # Decoys make a single illustrated heading a genuine optical choice.
    names = sorted(
        {q for q in heads if len(q) == 1 and volume.han(q)}.union(
            "左右上下日月水火山木田石"
        )
    )
    a, b, c = zip(*shape_names.printed(names))
    return shape_names.Alphabet.make(a, np.asarray(b, dtype=bool), np.stack(c))


def load(folder=ROOT, *, full=False, names=None):
    f = Path(folder)
    hashes = json.loads((f / MANIFEST).read_bytes())["weights"]
    if (
        set(hashes) != set(FILES)
        or hashes[FILES[1]] != FIELD_READER
        or hashes[FILES[2]] != layout.CHECKSUM
    ):
        raise ValueError("Unexpected edition of the selector or page detector")

    def net(k, model):
        return quote.restore(f / k, hashes[k], model)

    if full:
        if quote.digest(SHAPES) != VERIFY_SHAPES:
            raise ValueError("The research alphabet has changed")
        alpha = shape_names.Alphabet.load(SHAPES)
    else:
        if names is None:
            raise ValueError("Provide a printed alphabet or the local edition")
        alpha = names_for(names)
    return quote.Reader(
        net(FILES[0], quote.visual_subject.Locator()),
        alpha,
        net(FILES[1], quote.glance.Glance()),
    )


def input_stream(kind, value, folder=ROOT):
    if kind == "glyphs":
        return reading.restore({"glyphs.eqg": exchange.raw(value, 48 << 20)})
    if kind == "layout":
        return reading.folder(value)
    if kind == "image":
        # Segment first, preserving all unassigned ink. Verify the same input by recomposition.
        det = layout.detector(path=Path(folder) / FILES[2])
        return reading.take(exchange.read(kind, value), detector=det)
    if kind == "tokens" and isinstance(value, dict):
        return reading.take(exchange.pieces(value))
    return reading.take(exchange.read(kind, value))


def context(edition="commons", book=None):
    if book is not None:
        return custom(book)
    if edition not in ("commons", "fit"):
        raise ValueError(edition)
    return atlas_book.open_book(edition), None


@dataclass
class Result:
    visual: quote.Answer
    record: dict
    files: dict[str, bytes]


def ask(reader, book, stream, *, trace=True):
    """Produce the answer channel before drawing any explanation or reading its label."""
    question = stream.picture()
    value = reader.answer(book, question)
    files = value.assets()
    audit = dict(
        status=value.status,
        opening=asdict(value.opening),
        row_zero_based=value.decision.address,
        scores=value.decision.scores,
        request=ink.visual_hash(question),
    )
    if trace:
        files["question.png"] = png(question)
        files.update({"input/" + k: v for k, v in stream.assets().items()})
        if value.sheet is not None:
            files["page.png"] = png(value.sheet.picture)
            audit["page"] = ink.visual_hash(value.sheet.picture)
    if value.reply is not None:
        i = value.decision.address
        table = quote.table_for(book, value.opening.title)
        slot = table.rows[i]
        if slot.ink != value.reply:
            raise ValueError("The entry was modified while reading")
        audit.update(
            box=value.sheet.boxes[i],
            ink=value.reply.digest,
            caption=slot.label,
            citations=slot.addresses,
            source_reading=slot.reading,
        )
    audit["files"] = {k: sha256(v).hexdigest() for k, v in files.items()}
    return Result(value, audit, files)


def save(result, folder):
    directory = Path(folder)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError("Use a new or empty output directory")
    for k, raw in result.files.items():
        (directory / k).parent.mkdir(exist_ok=True)
        (directory / k).write_bytes(raw)
    (directory / "result.json").write_text(
        json.dumps(result.record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    take = parser.add_mutually_exclusive_group(required=True)
    for src in ("text", "image", "layout", "tokens", "glyphs"):
        take.add_argument("--" + src, metavar="QUESTION" if src == "text" else "PATH")
    edition = parser.add_mutually_exclusive_group()
    edition.add_argument(
        "--book", type=Path, help="Private JSON dictionary with relative image files"
    )
    edition.add_argument(
        "--edition",
        choices=("commons", "fit"),
        default="commons",
        help="The research fit book requires the original private files",
    )
    parser.add_argument("--weights", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None):
    a = arguments(argv)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    kind = next(
        k
        for k in ("text", "image", "layout", "tokens", "glyphs")
        if getattr(a, k) is not None
    )
    channel = input_stream(kind, getattr(a, kind), folder=a.weights)
    library, names = context(a.edition, a.book)
    with library as book:
        alphabet = book.entries if names is None and a.edition == "commons" else names
        model = load(a.weights, full=a.edition == "fit", names=alphabet)
        result = ask(model, book, channel)
        save(result, a.out)
    print(
        json.dumps(
            dict(
                status=result.visual.status,
                directory=str(a.out),
                selected=result.record.get("caption"),
                source_reading=result.record.get("source_reading"),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
