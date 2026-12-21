"""Acquire the paired source roster and isolate reference material."""

import math
from io import BytesIO
from collections import Counter, defaultdict
from zipfile import ZipFile
import sys
from PIL import Image, ImageOps
from research.visual_dialogue import common as c
from research.answer_region import source as photo, study as old
from equisymbol.visual_dialogue import ink, answer_region as r
from . import study as s, fetch as f

ZIP = "train_val_images.zip"
IMAGES = f.DATA / ZIP
PUBLIC_KEYS = (
    "id",
    "member",
    "size",
    "image_id",
    "position",
    "question",
    "raw",
    "rgb",
    "grid",
    "print",
    "donor",
    "ordinal",
)
STORES = ("train", "validation", "reference")


def text(x):
    if not isinstance(x, str):
        raise ValueError("Non-text spelling")
    return c.normalize(x)


def rectangle(points, size):
    if (
        len(points) < 6
        or len(points) % 2 != 0
        or not all(math.isfinite(t) for t in points)
    ):
        return None
    x, y = points[::2], points[1::2]
    if min(x) >= max(x) or min(y) >= max(y):
        return None
    area = math.fsum(x[i - 1] * y[i] - x[i] * y[i - 1] for i in range(len(x)))
    if not area:
        return None
    left, t = max(0, math.floor(min(x))), max(0, math.floor(min(y)))
    r, b = min(size[0], math.ceil(max(x))), min(size[1], math.ceil(max(y)))
    return [left, t, r, b] if left < r and t < b else None


def majority(answers):
    if len(answers) != 10:
        raise ValueError("Expected ten answers")
    return next(
        (a for a, n in Counter(map(text, answers)).items() if a and n >= 6), None
    )


def filter_request(entry, labels, split, i):
    image = entry["image_id"]
    key = entry["question_id"]
    size = [entry["image_width"], entry["image_height"]]
    if entry["set_name"] != split or not isinstance(key, int) or isinstance(key, bool):
        raise ValueError("Unexpected edition")
    name = majority(entry["answers"])
    if name is None:
        return "no_consensus", None
    if image not in labels["imgs"]:
        return "no_shared_image", None
    meta = labels["imgs"][image]
    if (
        meta["id"] != image
        or [meta["width"], meta["height"]] != size
        or meta["set"] != split
    ):
        raise ValueError("Coordinate mismatch")
    marks = labels["imgToAnns"][image]
    words = []
    for mark in marks:
        row = labels["anns"][mark]
        if row["id"] != mark or row["image_id"] != image:
            raise ValueError("Broken word address")
        tag = text(row["utf8_string"])
        if tag and tag != ".":
            words.append((tag, mark))
    hits = [k for word, k in words if word == name]
    if not hits:
        return "no_word", None
    if len(hits) > 1:
        return "multiple", None
    label = labels["anns"][hits[0]]
    box = rectangle(label["points"], size)
    if not box or label["area"] <= 0:
        return "bad_polygon", None
    q = entry["question"]
    return "eligible", dict(
        id=key,
        member="train_images/" + image + ".jpg",
        position=i,
        image_id=image,
        size=size,
        box=box,
        word=hits[0],
        question=q,
        answers=entry["answers"],
        name=name,
        legible=len(words),
        narrow=name not in text(q) and len(words) >= 5,
    )


def decode(raw, size):
    with Image.open(BytesIO(raw), formats=("JPEG",)) as pic:
        if pic.tell() != 0 or pic.width * pic.height > ink.MAX_PIXELS:
            raise ValueError("Invalid photograph")
        # The official annotation dimensions determine which axes were labelled.
        if list(pic.size) == size:
            return pic.convert("RGB")
        upright = ImageOps.exif_transpose(pic)
        if list(upright.size) != size:
            raise ValueError("Mismatched annotation dimensions")
        return upright.convert("RGB")


def member(z, src):
    raw = z.read(src["member"])
    image = decode(raw, src["size"])
    if c.digest(raw) != src["raw"] or ink.visual_hash(image) != src["rgb"]:
        raise ValueError("Image changed")
    return image


def read_questions(split):
    if split not in ("train", "val"):
        raise ValueError("Use training and validation")
    q = c.orjson.loads((f.DATA / ("TextVQA_0.5.1_" + split + ".json")).read_bytes())
    if (q["dataset_name"], q["dataset_type"], q["dataset_version"]) != (
        "textvqa",
        split,
        "0.5.1",
    ):
        raise ValueError("Unexpected source")
    data = q["data"]
    if len(set(x["question_id"] for x in data)) != len(data):
        raise ValueError("Question collision")
    return data


def selected(split):
    questions = read_questions(split)
    data = c.orjson.loads((f.DATA / ("TextOCR_0.1_" + split + ".json")).read_bytes())
    seen = set()
    for image_id, ids in data["imgToAnns"].items():
        for k in ids:
            if k in seen or data["anns"][k]["image_id"] != image_id:
                raise ValueError("Ambiguous word row")
            seen.add(k)
    if data["anns"].keys() != seen:
        raise ValueError("Missing word assignment")
    count = Counter()
    out = []
    for i, q in enumerate(questions):
        reason, v = filter_request(q, data, split, i)
        count[reason] += 1
        if v:
            out.append(v)
    flags = sum(row["utf8_string"] == "." for row in data["anns"].values())
    return out, dict(
        questions=len(questions),
        photographs=len({q["image_id"] for q in questions}),
        shared=len(data["imgs"]),
        labels=len(seen),
        dots=flags,
        selection=dict(count),
    )


def audit(z, questions):
    images = {}
    for row in questions:
        file = row["member"]
        if file in images:
            if row["size"] != images[file]["size"]:
                raise ValueError("Inconsistent geometry")
            continue
        raw = z.read(file)
        p = decode(raw, row["size"])
        hw = r.field.grid(p.size, r.BUDGET)
        if hw[0] > p.height or hw[1] > p.width:
            raise ValueError("Unsupported resolution")
        images[file] = dict(
            raw=c.digest(raw), rgb=ink.visual_hash(p), grid=list(hw), size=list(p.size)
        )
        if len(images) % 2000 == 0:
            print("images", len(images), flush=True)
    return images


def disjoint(a, b):
    left, t, u, v = a
    x, y, s, w = b
    return u <= x or v <= y or left >= s or t >= w


def pairs(rows):
    chosen = {}
    before = defaultdict(list)
    for x in rows:
        key = x["rgb"]
        if key in chosen:
            continue
        for y in before[key]:
            if y["name"] != x["name"] and disjoint(y["box"], x["box"]):
                chosen[key] = (y["ordinal"], x["ordinal"])
                break
        before[key].append(x)
    return list(chosen.values())


def donor(rows, i):
    for j in range(1, len(rows)):
        k = (i + j) % len(rows)
        if rows[i]["rgb"] != rows[k]["rgb"] and rows[i]["print"] != rows[k]["print"]:
            return k
    raise ValueError("No eligible exchange")


def finish(rows, photos, held=False):
    for i, rq in enumerate(rows):
        rq.update(photos[rq["member"]], ordinal=i, donor=None)
        q = photo.question(rq["question"])
        rq["print"] = ink.visual_hash(q.picture())
    if held:
        for i, v in enumerate(rows):
            v["donor"] = donor(rows, i)
    return rows


def profile(rows, seen):
    return dict(
        count=len(rows),
        images=len({r["rgb"] for r in rows}),
        prompts=len({r["print"] for r in rows}),
        unique_words=len({r["name"] for r in rows}),
        narrow=sum(v["narrow"] for v in rows),
        below_one_row=sum(
            (v["box"][3] - v["box"][1]) * v["grid"][0] < v["size"][1] for v in rows
        ),
        vizwiz_fit=sum(r["rgb"] in seen for r in rows),
        sites=sum(math.prod(v["grid"]) for v in rows),
    )


def sources():
    _, past, _ = photo.sources(s.PHOTO)
    seen = {v["rgb"] for v in past}
    val, vcount = selected("val")
    train, tcount = selected("train")
    validation = read_questions("val")
    ids = {v["image_id"] for v in validation}
    with ZipFile(IMAGES) as z:
        if len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("Duplicate member")
        photos = audit(
            z,
            [
                dict(
                    member="train_images/" + q["image_id"] + ".jpg",
                    size=[q["image_width"], q["image_height"]],
                )
                for q in validation
            ],
        )
        held = {i["rgb"] for i in photos.values()}
        images = audit(z, train)
    fit = [
        v
        for v in train
        if v["image_id"] not in ids and images[v["member"]]["rgb"] not in held
    ]

    def rank(v):
        return c.digest("1200436/train/" + str(v["id"]))

    chosen = sorted(fit, key=rank)[:6468]
    finish(chosen, images)
    finish(val, photos, True)
    tcount.update(
        available=len(fit), removed=len(train) - len(fit), kept=profile(chosen, seen)
    )
    printset = {r["print"] for r in chosen}
    vcount.update(
        kept=profile(val, seen),
        pairs=len(pairs(val)),
        all_unique=len(held),
        fit_questions=sum(x["print"] in printset for x in val),
    )
    qualified = (
        len(chosen) >= 4096 and len(val) >= 512 and vcount["kept"]["images"] >= 256
    )
    return chosen, val, dict(training=tcount, validation=vcount, qualified=qualified)


def path(k):
    if k not in STORES:
        raise ValueError(k)
    return f.W / (k + ".jsonl.gz")


def roster(pin):
    receipt = s.read("source", pin)
    if not receipt["qualified"]:
        raise ValueError("Insufficient data")
    return receipt


def data(key, stamp):
    if key not in ("train", "validation"):
        raise ValueError("Inputs only")
    rows = list(c.consume(path(key), stamp["files"][key]))
    which = "training" if key == "train" else "validation"
    if len(rows) != stamp[which]["kept"]["count"] or any(
        v["ordinal"] != i for i, v in enumerate(rows)
    ):
        raise ValueError("Missing requests")
    if key == "validation" and any(set(x) != set(PUBLIC_KEYS) for x in rows):
        raise ValueError("Unexpected validation labels")
    return rows


def main(pin):
    start = s.start("source")
    bound = s.bind("source", old.path("source"))
    f.sealed(pin)
    train, val, info = sources()
    rows = dict(
        train=train,
        validation=[{k: v[k] for k in PUBLIC_KEYS} for v in val],
        reference=val,
    )
    files = {k: c.rows(path(k), v) for k, v in rows.items()}
    for k in ("train", "validation"):
        if rows[k] != data(k, dict(info, files=files)):
            raise ValueError("Lost source data")
    s.release(
        "source", start, bound, edition=pin, files=files, previous=s.PHOTO, **info
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
