"""Project only photograph and question. Validation targets have a separate join."""

from collections import Counter
from io import BytesIO
import re
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
from equisymbol.visual_dialogue import ink, reading, shared_reader
from equisymbol.visual_dialogue import answer_region as r
from research.visual_dialogue import common as c, prepare
from research.ink_prediction import study as prior
from . import fetch, study as s

ROSTER = "projection.jsonl.gz"
KINDS = {"train": s.TRAIN, "val": s.VALID}


def edition(pin, keys):
    if not pin:
        raise ValueError("Edition digest required")
    doc = c.read(fetch.SEAL, pin)
    if doc["protocol"] != fetch.PLAN or set(doc["files"]) != set(fetch.FILES):
        raise ValueError("Unknown edition")
    for key in keys:
        rec = doc["files"][key]
        name, size, etag = fetch.FILES[key]
        if (rec["url"], rec["bytes"], rec["etag"]) != (fetch.SOURCE + name, size, etag):
            raise ValueError("Incorrect edition metadata")
        c.check(fetch.archive(key), rec["sha256"])
    return doc


def select(split, name, x, i):
    if (
        split not in KINDS
        or re.fullmatch(r"VizWiz_" + split + r"_\d{8}\.jpg", name) is None
        or not isinstance(x["question"], str)
        or not x["question"].strip()
        or "<|" in x["question"]
        or min(x["width"], x["height"]) < 1
    ):
        raise ValueError("Unexpected photographic source or question")
    return dict(
        split=split,
        member=split + "/" + name,
        ordinal=i,
        question=x["question"],
        size=[x["width"], x["height"]],
    )


def project(split):
    if split not in KINDS:
        raise ValueError("Use training and validation only")
    with ZipFile(fetch.archive("annotations")) as z:
        block = c.orjson.loads(z.read(split + "_grounding.json"))
        if len(block) != KINDS[split]:
            raise ValueError("Unexpected row count")
        return [select(split, k, v, i) for i, (k, v) in enumerate(block.items())]


def question(text):
    full = text + shared_reader.SUFFIX
    obj = reading.take(full)
    if obj.spelling() != full or not ink.supported(full):
        raise ValueError("Question not legible")
    return obj


def decode(data, row):
    with Image.open(BytesIO(data), formats=("JPEG",)) as raw:
        orientation = int(raw.getexif().get(274, 1))
        if raw.tell() or orientation not in (1, 6):
            raise ValueError("Unexpected primary photograph or orientation")
        if list(raw.size) == row["size"]:
            return raw.convert("RGB"), orientation
        # The publisher labels the upright axes of portrait phone photographs.
        # Keep its pixel grid unchanged and orient the JPEG once as on the desk.
        if orientation != 6 or list(raw.size[::-1]) != row["size"]:
            raise ValueError("Wrong axes or primary photograph")
        return ImageOps.exif_transpose(raw).convert("RGB"), orientation


def photo(z, row):
    raw = z.read(row["member"])
    image, orientation = decode(raw, row)
    if (
        c.digest(raw) != row["raw"]
        or ink.visual_hash(image) != row["rgb"]
        or orientation != row["orientation"]
    ):
        raise ValueError("Changed photograph")
    return image


def mask(raw, size):
    with Image.open(BytesIO(raw), formats=("PNG",)) as original:
        if list(original.size) != list(size) or original.mode != "L":
            raise ValueError("Wrong mask depth or dimensions")
        buf = np.array(original)
    if not np.all((buf == 0) | (buf == 255)):
        raise ValueError("Masks must be binary")
    return buf != 0


def training_mask(z, row):
    if row["split"] != "train" or not row["member"].startswith("train/"):
        raise ValueError("Only training masks in this phase")
    return mask(z.read(row["member"][:-4] + ".png"), row["size"])


def order(rows, n=s.SUBSET):
    if not rows:
        raise ValueError("No questions")
    first = {}
    keys = [" ".join(x["question"].lower().split()) for x in rows]
    if len(set(keys)) < 2:
        raise ValueError("No valid exchange")
    for i, row in enumerate(rows):
        first.setdefault(row["rgb"], i)
    if len(first) < n:
        raise ValueError("Need more distinct photos")
    choices = sorted(first, key=lambda key: c.digest("answer-region/1200425/" + key))[
        :n
    ]
    eligible = {first[x] for x in choices}
    out = []
    for i, row in enumerate(rows):
        j = (i + 1) % len(rows)
        while keys[i] == keys[j]:
            j = (j + 1) % len(rows)
        out.append(dict(row, donor=j, inspect=i in eligible))
    return out


def raw_projection(split):
    with ZipFile(fetch.archive(split)) as z:
        for row in project(split):
            data = z.read(row["member"])
            image, orientation = decode(data, row)
            constant = all(lo == hi for lo, hi in image.getextrema())
            q = question(row["question"])
            pixels = ink.visual_hash(q.picture())
            hw = r.field.grid(image.size, r.BUDGET)
            if min(image.size[0] - hw[1], image.size[1] - hw[0]) < 0:
                raise ValueError("Site smaller than pixel")
            yield dict(
                row,
                rgb=ink.visual_hash(image),
                raw=c.digest(data),
                orientation=orientation,
                print=pixels,
                constant=constant,
                grid=list(hw),
            )
            if row["ordinal"] % 512 == 511:
                print(split, row["ordinal"] + 1, flush=True)


def previous():
    meta = c.closed("planes-fit.json", prior.FIT)
    if meta["receipt"] != prior.TRAIN:
        raise ValueError("Wrong adaptation")
    rows = c.consume(
        prepare.files("fit") / "turns.jsonl.gz", meta["files"]["turns.jsonl.gz"]
    )
    pictures = set()
    for i, row in enumerate(rows):
        if i != row["row"]:
            raise ValueError("Out of order")
        pictures.update(p["rgb"] for p in row["student"]["planes"])
    if i + 1 != 32768:
        raise ValueError("Incomplete image ledger")
    return pictures


def summary(rows, old):
    def counts(key):
        return len({x[key] for x in rows})

    return dict(
        rows=len(rows),
        distinct_images=counts("rgb"),
        distinct_raw=counts("raw"),
        distinct_questions=counts("question"),
        distinct_question_images=counts("print"),
        constant=sum(x["constant"] for x in rows),
        orientation=Counter(str(x["orientation"]) for x in rows),
        seen_in_adaptation=sum(x["rgb"] in old for x in rows),
        sites=sum(int(np.prod(x["grid"])) for x in rows),
    )


def partition(rows):
    val = [x for x in rows if x["split"] == "val"]
    train = [x for x in rows if x["split"] == "train"]
    if not (len(train) == s.TRAIN and len(val) == s.VALID and rows == train + val):
        raise ValueError("Missing, extra or unordered images")
    for data in (train, val):
        if [x["ordinal"] for x in data] != list(range(len(data))):
            raise ValueError("Wrong order")
    protected = {x["rgb"] for x in val}
    return [x for x in train if x["rgb"] not in protected], val


def sources(pin):
    meta = s.read("source", pin)
    rows = list(c.consume(s.W / ROSTER, meta["projection"]))
    train, val = partition(rows)
    if len(train) != meta["retained"]["rows"] or val != order(val):
        raise ValueError("Reconstructed roster does not match")
    return meta, train, val


def main(edition_pin):
    start = s.start("source")
    bound = s.bind(
        "source",
        s.A / "axes.md",
        c.E / "planes-fit.json",
        prior.R / "study.py",
        c.R / "prepare.py",
    )
    edition(edition_pin, fetch.FILES)
    old = previous()
    train = list(raw_projection("train"))
    val = order(list(raw_projection("val")))
    kept, _ = partition(train + val)
    areas = []
    with ZipFile(fetch.archive("masks")) as z:
        for row in train:
            label = training_mask(z, row)
            areas.append(float(label.mean()))
    pin = c.rows(s.W / ROSTER, train + val)
    train_q = {x["print"] for x in kept}
    s.release(
        "source",
        start,
        bound,
        edition=edition_pin,
        projection=pin,
        train=summary(train, old),
        retained=summary(kept, old),
        validation=summary(val, old),
        dropped=len(train) - len(kept),
        intervention=sum(x["inspect"] for x in val),
        matching_question_pixels=sum(x["print"] in train_q for x in val),
        identical_donor_print=sum(x["print"] == val[x["donor"]]["print"] for x in val),
        training_masks=dict(
            empty=areas.count(0.0),
            full=areas.count(1.0),
            min=min(areas),
            mean=float(np.mean(areas)),
            max=max(areas),
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
