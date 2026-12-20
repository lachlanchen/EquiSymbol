"""Read an uncut page and return the answer as a sequence of the original marks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from PIL import Image

from radial.ilm.paper import BookInput
from radial.ilm.tokens import Pieces
from radial.stream_selection_base import lexicon
from radial.stream_folio import Folio, png
from . import located, located_load
from .field import Pages
from .visible_reply import Carrier


def read(path):
    with Path(path).open("rb") as stream:
        data = stream.read((32 << 20) + 1)
    if not data or len(data) > 32 << 20:
        raise ValueError("Expected one file of at most 32 MiB")
    return data


def input_value(key, value, joint, *, question=False):
    if key == "image":
        return read(value)
    if key == "packet":
        return Carrier.receive(joint, read(value)).ink
    if key == "tokens":
        ids = json.loads(value)
        if (
            not isinstance(ids, list)
            or not 1 <= len(ids) <= 4096
            or not all(
                isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in ids
            )
        ):
            raise ValueError("Supply a JSON list of native token IDs")
        value = Pieces.native(ids)
    elif key == "text":
        if question:
            return value
    else:
        raise ValueError("Unknown source format")
    return Folio(tuple(BookInput("trained").stream(value).blind().cells))


def answer_strip(folio):
    """Readable montage, with the contents of every rectangle left unchanged."""
    if not len(folio):
        return None
    limit = max(1280, max(x.width for x in folio.cells) + 24)
    x = y = 10
    row = w = 0
    items = []
    for g in folio.cells:
        if x + g.width + 10 > limit and x > 10:
            x = 10
            y += row + 12
            row = 0
        row = max(row, g.height)
        items.append((x, y, g))
        x += g.width + 10
        w = max(w, x)
    h = y + row + 10
    if h * w > 32_000_000 or max(h, w) > 16384:
        return None
    image = Image.new("RGBA", (w, h), "white")
    for x, y, g in items:
        image.paste(g.original(), (x, y))
    return png(image)


def export(joint, answer):
    archive = Pages()
    fields = {}
    for key, value in (
        ("source", answer.original),
        ("characters", answer.divided),
        ("reading", answer.reading),
    ):
        if not len(value):
            continue
        fields[key] = archive.add(key, value)
        stream = Carrier.make(joint, value)
        archive.files[key + ".eqg"] = stream.payload
        fields[key].update(
            packet=key + ".eqg",
            addresses=list(stream.addresses),
            pictures_without_name=list(stream.unidentified),
        )
    preview = answer_strip(answer.original)
    if preview is not None:
        archive.files["answer.png"] = preview
    return archive, fields


def args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--digest", required=True, help="SHA-256 of the verified models.json"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--arm", choices=located.ip.ARMS, default="visual")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--no-spelling", action="store_true", help="Return the selected ink alone"
    )
    for field in ("page", "question"):
        group = parser.add_mutually_exclusive_group(required=True)
        for mode in ("image", "packet", "tokens", "text"):
            flag = f"--{field}-{mode}"
            shorter = {"page-image": "--page", "question-text": "--question"}.get(
                flag[2:]
            )
            group.add_argument(
                *([flag, shorter] if shorter else [flag]),
                dest=field,
                type=lambda x, m=mode: (m, x),
                metavar=mode.upper(),
            )
    return parser.parse_args(argv)


def main(argv=None):
    a = args(argv)
    if a.out_dir.exists():
        raise FileExistsError(a.out_dir)
    joint = lexicon()[1]
    source = input_value(*a.page, joint)
    question = input_value(*a.question, joint, question=True)
    start = perf_counter()
    reader = located_load.load(a.digest, arms=(a.arm,), device=a.device)
    loaded = perf_counter()
    page = reader.open(source)
    match = reader.select(page, question)[a.arm]
    picked = perf_counter()
    answer = reader.output(page, match, spell=not a.no_spelling)
    end = perf_counter()
    archive, fields = export(joint, answer)
    output = dict(
        model=a.digest,
        arm=a.arm,
        parameters=reader.inventory(a.arm),
        status="selected" if match else "empty",
        page=page.binding,
        proposals=len(page.proposals),
        interval=None if match is None else vars(match),
        size=page.origin.size,
        boxes=answer.boxes,
        character_boxes=answer.coordinates,
        character_owner=answer.owner,
        streams=fields,
        spelling=None if a.no_spelling else answer.spelling(),
        seconds=dict(
            load=loaded - start, locate=picked - loaded, return_ink=end - picked
        ),
    )
    archive.commit(a.out_dir, output)
    print(
        json.dumps(
            {k: output[k] for k in ("arm", "status", "interval", "spelling", "boxes")},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
