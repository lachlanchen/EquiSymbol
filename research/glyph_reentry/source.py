"""Build aligned full-page and fine-scale training rasters. No evaluation targets."""

from collections import Counter
from functools import lru_cache
from zipfile import ZipFile
from pathlib import Path
import sys

import cv2
import numpy as np

from radial.ilm.tokens import lexicon
from equisymbol.visual_dialogue import glyph_query as g, ink, reading
from research.printed_address import source as photos
from . import study as s
from .study import c, fetch


LABELS = s.W / "train.jsonl.gz"
PAGES = s.W / "photos.u8"
CUTS = s.W / "words.u8"
QUERIES = s.W / "templates.u8"
KEYS = s.W / "names.jsonl.gz"


def held(z):
    # Use only image identifiers and dimensions in the original split.
    rows = photos.read_questions("val")
    result = {}
    for q in rows:
        key = q["image_id"]
        if key not in result:
            size = [q["image_width"], q["image_height"]]
            raw = z.read("train_images/" + key + ".jpg")
            result[key] = ink.visual_hash(photos.decode(raw, size))
    if len(rows) != 5000 or len(result) != 3166 or len(set(result.values())) != 3166:
        raise ValueError("Unexpected held roster")
    return set(result), set(result.values())


def boxes(data, key, size, counts):
    for ref in data["imgToAnns"][key]:
        label = data["anns"][ref]
        assert label["image_id"] == key and label["id"] == ref
        name = label["utf8_string"].strip()
        text = photos.text(name)
        if text in (".", ""):
            counts["unreadable"] += 1
            continue
        region = photos.rectangle(label["points"], size)
        if label["area"] <= 0 or region is None:
            counts["invalid"] += 1
            continue
        yield dict(id=ref, box=region, text=name, name=text)


def write(out, x):
    assert x.dtype == np.uint8
    if out.write(x.tobytes()) != x.size:
        raise IOError("Short raster write")


@lru_cache(maxsize=4096)
def tile(k):
    return g.gray(lexicon().alphabet.spelling.cell(k).original())


def render(name):
    patch = g.printed(np.hstack([tile(k) for k in name]))
    if patch is None:
        raise ValueError("Blank text tile")
    return patch


def prepare(out):
    data = c.orjson.loads((fetch.DATA / "TextOCR_0.1_train.json").read_bytes())
    cursor = 0
    counts = Counter()
    missing = Counter()
    printed = {}
    names = {}
    rgb = set()
    all_refs = set()
    population = list(data["imgs"])
    lengths = []
    sizes = []
    with ZipFile(photos.IMAGES) as z, (out / PAGES.name).open("xb") as frames, (
        out / CUTS.name
    ).open("xb") as crops, (out / QUERIES.name).open("xb") as templates:
        ids, exclude = held(z)
        indexed = set(z.namelist())

        def stream():
            nonlocal cursor
            for k in sorted(population):
                meta = data["imgs"][k]
                assert meta["id"] == k and meta["set"] == "train"
                size = [meta["width"], meta["height"]]
                member = "train_images/" + k + ".jpg"
                for ref in data["imgToAnns"].get(k, []):
                    assert ref not in all_refs
                    all_refs.add(ref)
                if k in ids:
                    missing["id"] += 1
                    continue
                if member not in indexed:
                    missing["missing"] += 1
                    continue
                labels = (
                    list(boxes(data, k, size, counts)) if k in data["imgToAnns"] else []
                )
                if not labels:
                    missing["no_words"] += 1
                    continue
                raw = z.read(member)
                img = photos.decode(raw, size)
                key = ink.visual_hash(img)
                if key in exclude:
                    missing["duplicate"] += 1
                    continue
                pix = g.gray(img)
                grid, plane = g.view(pix)
                write(frames, grid)
                for label in labels:
                    crop = g.word(pix, label["box"])
                    label["row"] = cursor
                    label["pixels"] = c.digest(crop.tobytes())
                    write(crops, crop)
                    cursor += 1
                    name = label.pop("name")
                    text = label.pop("text")
                    label["class"] = names.setdefault(name, len(names))
                    variants = [name, text, text.upper()]
                    keys = []
                    for word in variants:
                        if word not in printed:
                            index = len(printed)
                            arr = render(word)
                            if index % 1009 == 0:
                                np.testing.assert_array_equal(
                                    arr, g.marks(reading.spelled(word))
                                )
                            printed[word] = index
                            write(templates, arr)
                        keys.append(printed[word])
                    label["keys"] = keys
                    lengths.append(len(name))
                n = len(sizes)
                sizes.append(len(labels))
                rgb.add(key)
                yield dict(
                    ordinal=n,
                    image=k,
                    member=member,
                    source=c.digest(raw),
                    rgb=key,
                    size=size,
                    plane=list(plane),
                    low=c.digest(grid.tobytes()),
                    labels=labels,
                )
                if (n + 1) % 1000 == 0:
                    print(n + 1, cursor, len(printed), flush=True)

        c.rows(out / LABELS.name, stream())
        assert len(all_refs) == len(data["anns"])
        assert sum(missing.values()) + len(sizes) == len(population)
        assert not rgb & exclude

    assert (out / CUTS.name).stat().st_size == g.H * g.W * cursor
    assert (out / QUERIES.name).stat().st_size == g.H * g.W * len(printed)
    assert (out / PAGES.name).stat().st_size == g.SIDE * g.SIDE * len(sizes)
    c.rows(out / KEYS.name, ({"class": v, "text": k} for k, v in names.items()))
    return dict(
        images=len(population),
        annotations=len(all_refs),
        used=len(sizes),
        different=len(rgb),
        omitted=missing,
        held=len(exclude),
        overlap=0,
        words=cursor,
        unusable_on_scanned_pages=counts,
        types=len(names),
        templates=len(printed),
        max_length=max(lengths),
        max_count=max(sizes),
        above_256=sum(max(0, x - 256) for x in sizes),
        long=sum(x > 16 for x in lengths),
        eligible=len(rgb) >= 18000 and cursor >= 400000,
    )


def read(pin, keys):
    data, b = s.read("source", pin)
    assert data["roster"]["eligible"] and data["roster"]["overlap"] == 0
    for key in keys:
        c.check(key, data["files"][key.name])
    return data, b


def main(pin):
    t = s.begin("source")
    if pin != s.SOURCE:
        raise ValueError("Original source pin required")
    cv2.setNumThreads(1)
    fetch.sealed(s.EDITION)
    receipt = photos.roster(pin)
    assert receipt["validation"]["kept"]["count"] == 1584
    b = s.bind()
    files = [PAGES, CUTS, LABELS, QUERIES, KEYS]
    if any(p.exists() for p in files):
        raise FileExistsError("Source already exists")
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=s.W) as tmp:
        private = Path(tmp)
        counts = prepare(private)
        for path in files:
            (private / path.name).rename(path)
    details = {p.name: c.sha(p) for p in files}
    s.publish(
        "source",
        t,
        b,
        alias=pin,
        roster=counts,
        files=details,
        bytes={p.name: p.stat().st_size for p in files},
    )
    print(counts)


if __name__ == "__main__":
    main(*sys.argv[1:])
