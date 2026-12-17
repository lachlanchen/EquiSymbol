"""Prepare camera and name strips from the training source. Never open the labels on other pages."""

from __future__ import annotations
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
from time import perf_counter
from zipfile import ZipFile
import sys

import numpy as np

from equisymbol import form_ink as ink, form_queries as q, form_vision as v
from research.emit_stream_inline import receipt
from research.glyph_law.inputs import bounds
from research.question_change import paths as check
from . import data as d

PROTOCOL = "fe40d21b9b265bdde4853928e9ea25b58d3541bd64be6a15f98ca681328f5c90"
MATERIAL = "1a1d4e9581d238eb345d9767ae00207d527e005424253d2261e3001717ec9c61"
TRAINING = "c49dee324e6e55bf673562dd380c79c62e5e9e0a1d02fcae7d08481f2707af25"
OUT = d.HERE / "course.json"
HOME = d.PRIVATE / "training"
PAGES = HOME / "pages.npy"
ARRAYS = HOME / "course.npz"
STRIPS = HOME / "strips.npy"
CAP = 512
MAX_LINKS = 64


def digest(files):
    return {str(k): d.sha(k) for k in files}


def binding(pin):
    if (
        pin != TRAINING
        or d.sha(d.HERE / "training.md") != pin
        or d.sha(d.HERE / "protocol.md") != PROTOCOL
    ):
        raise ValueError("Expected fit registration")
    d.check(MATERIAL, [d.TRAIN])
    return dict(
        plan=PROTOCOL,
        corpus=MATERIAL,
        training=pin,
        code=digest(
            (
                "research/form_queries/course.py",
                "equisymbol/form_queries.py",
                "equisymbol/form_vision.py",
            )
        ),
    )


def read_page(row, zips, stack):
    archive = d.source_locator(row)
    if archive not in zips:
        zips[archive] = stack.enter_context(ZipFile(archive))
    raw = zips[archive].read(row["name"])
    if d.digest(raw) != row["source"]:
        raise ValueError("Changed page")
    im = ink.picture(raw)
    assert im.size == (row["width"], row["height"]) and row["pixels"] == d.digest(im.tobytes())
    return im


@lru_cache(maxsize=1024)
def render(name, face):
    return v.query(ink.query(name, face))


def main(pin):
    start = perf_counter()
    root = bounds(6, False)
    lock = binding(pin)
    if OUT.exists():
        raise FileExistsError("Keep the source receipt")
    HOME.mkdir(exist_ok=True, parents=True)
    pages = d.open_rows(MATERIAL, d.TRAIN)
    n = sum(
        bool(e["box"] and e["role"] == "question" and d.normalize(e["name"]))
        for row in pages
        for e in row["entities"]
    )
    strips = np.lib.format.open_memmap(
        STRIPS, mode="w+", dtype=np.uint8, shape=(n, 3, q.HEIGHT, q.WIDTH)
    )
    pictures = np.lib.format.open_memmap(
        PAGES, mode="w+", dtype=np.uint8, shape=(len(pages), q.SIDE, q.SIDE)
    )
    shapes = np.zeros((len(pages), CAP, 4), np.float32)
    roles = np.full((len(pages), CAP), -1, np.int16)
    links = np.full((len(pages), MAX_LINKS, 3), -1, np.int32)
    strings = []
    names = {}
    kinds = Counter()
    archives = {}

    with ExitStack() as stack:
        for i, row in enumerate(pages):
            assert row["split"] == "train"
            page = read_page(row, archives, stack)
            gray = v.single_channel(page)
            sheet = v.Square.for_size(*page.size)
            pictures[i] = sheet.plane(page)
            group = [entity for entity in row["entities"] if entity["box"]]
            group.sort(key=lambda x: (x["box"][2] - x["box"][0]) * (x["box"][3] - x["box"][1]))
            address = {}
            sr = {}
            assert len(group) <= CAP
            for j, r in enumerate(group):
                address[r["id"]] = j
                shapes[i, j] = sheet.to_square(r["box"])
                role = r["role"]
                roles[i, j] = q.ROLES.index(role)
                kinds[role] += 1
                if role == "question" and (label := d.normalize(r["name"])):
                    key = names.setdefault(label, len(names))
                    index = sr[r["id"]] = len(strings)
                    strings.append((i, j, key))
                    x, y, right, bottom = r["box"]
                    strips[index, 0] = v.strip(gray[y:bottom, x:right])
                    for f, face in enumerate(ink.TYPE):
                        strips[index, f + 1] = render(r["name"], face)
            assert len(address) == len(group) and len(row["pairs"]) <= MAX_LINKS
            for z, p in enumerate(row["pairs"]):
                key, value = p["key"], p["value"]
                assert (
                    group[address[key]]["box"] == p["label"] and group[address[value]]["box"] == p["box"]
                )
                links[i, z] = (address[key], address[value], sr[key])
            if (i + 1) % 149 == 0:
                print(i + 1, len(strings), round(perf_counter() - start, 1), flush=True)
    assert len(strings) == n == 21462 and sum(kinds.values()) == 71999
    assert int((links[:, :, 0] >= 0).sum()) == 12562
    strips.flush()
    pictures.flush()
    del strips, pictures
    np.savez(ARRAYS, boxes=shapes, roles=roles, pairs=links, questions=np.asarray(strings, np.int32))
    info = dict(pages=len(pages), valid=kinds, keys=n, normalized_names=len(names), links=12562)
    check.save(
        OUT,
        dict(
            bindings=lock,
            measure=info,
            files={p.name: d.sha(p) for p in (ARRAYS, PAGES, STRIPS)},
            cost=receipt(root, start),
        ),
    )
    print(info, d.sha(OUT))


def saved(pin):
    doc = check.read(OUT, pin)
    if doc["bindings"] != binding(TRAINING):
        raise ValueError("Wrong course inputs")
    for f in (ARRAYS, PAGES, STRIPS):
        check.check(f, doc["files"][f.name])
    return doc


if __name__ == "__main__":
    main(sys.argv[1])
