"""Ask several questions about a collection of photographs and glyph streams."""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch

from .collection import CollectionReader, represent
from .stream import decode
from .vision import save


def image_path(root, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError("Supply a relative image name")
    file = (root / name).resolve()
    if not file.is_relative_to(root):
        raise ValueError("Keep media in the request directory")
    return file


def piece(root, part):
    if isinstance(part, str):
        return part
    if not isinstance(part, dict) or len(part) != 1:
        raise ValueError("Use text, image, ink, mark or token IDs")
    key, value = next(iter(part.items()))
    if key == "tokens":
        return decode(key, json.dumps(value))
    if key in ("ink", "mark", "image"):
        return decode(key, image_path(root, value))
    raise ValueError("Unknown piece")


def field(layer, root, value):
    if isinstance(value, list):
        if not 1 <= len(value) <= 256:
            raise ValueError("Give 1 to 256 stream parts per field")
        return layer.prepare(*(piece(root, x) for x in value))
    return piece(root, value)


def article(root, layer, record):
    if not isinstance(record, dict):
        raise ValueError("Each article needs an image or a heading and a body")
    if set(record) == {"image"}:
        return piece(root, record)
    if set(record) == {"title", "body"}:
        return (field(layer, root, record["title"]), field(layer, root, record["body"]))
    raise ValueError("Choose one source representation")


def execute(reader, request, *, pictures_only=False):
    """All restored state belongs to this call. No output can steer another question."""
    path = Path(request).resolve()
    root = path.parent
    raw = path.read_bytes()
    doc = json.loads(raw)
    if (
        set(doc) != {"questions", "articles"}
        or not isinstance(doc["questions"], list)
        or not isinstance(doc["articles"], list)
    ):
        raise ValueError("Provide an articles list and a questions list")
    if not 1 <= len(doc["questions"]) <= 4096 or not 2 <= len(doc["articles"]) <= 16:
        raise ValueError("Use 2 to 16 documents and 1 to 4096 questions")
    start = perf_counter()
    articles = [article(root, reader.layer, r) for r in doc["articles"]]
    pages = reader.open(articles)
    setup = perf_counter() - start
    answers = []
    files = {}
    for i, item in enumerate(doc["questions"]):
        begin = perf_counter()
        question = field(reader.layer, root, item)
        answer = pages.ask(question, project=False)
        entry, record = represent(reader, answer, pictures_only=pictures_only)
        names = {name: f"{i:04d}-" + name for name in record}
        files.update({names[name]: data for name, data in record.items()})
        entry.update(ordinal=i, files=names, seconds=perf_counter() - begin)
        answers.append(entry)
    return dict(
        request=sha256(raw).hexdigest(),
        pages=pages.inventory(),
        setup_seconds=setup,
        answers=answers,
        files={k: sha256(v).hexdigest() for k, v in files.items()},
    ), files


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("request", type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--checksum", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--selection", choices=("linked", "all"), default="linked")
    p.add_argument("--pictures-only", action="store_true")
    p.add_argument("--output", required=True, type=Path)
    x = p.parse_args(argv)
    torch.set_num_threads(1)
    if x.output.exists():
        raise FileExistsError(x.output)
    begin = perf_counter()
    model = CollectionReader.load(x.manifest, x.checksum, device=x.device, selection=x.selection)
    load_seconds = perf_counter() - begin
    meta, files = execute(model, x.request, pictures_only=x.pictures_only)
    meta.update(model=x.checksum, selection=x.selection, load_seconds=load_seconds)
    save(x.output, meta, files)
    print(json.dumps(meta, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
