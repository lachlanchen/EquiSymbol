"""Build the visual input population. No OCRBench answer columns are opened."""

from collections import Counter
from io import BytesIO
import os
from pathlib import Path
import sys
from zipfile import ZipFile

from PIL import Image, ImageOps
import pyarrow.parquet as pq

from research.visual_dialogue import common as c
from research.printed_address import fetch as f, source as photos
from research.ink_prediction import sources
from equisymbol.visual_dialogue import ink
from . import fetch
from .fetch import A, W

R = Path("research/visual_reconsideration")
POOL = ("train", "text", "en", "cn")
TASKS = {
    f"{stem} VQA {lang}": lang
    for lang in ("en", "cn")
    for stem in ("cognition", "reasoning")
}
PROJECT = "evidence/stream-v1/"
OLD = Path(PROJECT) / "printed-address"
EYE = Path(PROJECT) / "glyph-reentry"
DEV = "0a2c5e8e8fd3f4d9416cbc766356d499cb06906065943b0292944221a2f374f9"
TRAIN_EYE = "c827ef4bff40ecf8c3f5978767c6d945cfd23c452938282d07cec5f1bb1dd5d6"
EDITION = "7d9823d95fe6a19df3901c1dbaa32633598d40477e8586afdd468690d48b77cf"
IMAGE_FILE = f.DATA / "train_val_images.zip"


def bind():
    return sources.bindings() | c.pins(
        [R / n for n in ["fetch.py", "source.py"]]
        + [
            A / "protocol.md",
            OLD / "source.json",
            OLD / "edition.json",
            EYE / "source.json",
            "research/printed_address/source.py",
            "research/printed_address/fetch.py",
            "research/visual_dialogue/common.py",
            c.M / "ink.py",
        ]
    )


def verify(pictures=True):
    c.check(A / "protocol.md", fetch.PLAN)
    stamp = c.read(OLD / "source.json", DEV)
    ed = c.read(OLD / "edition.json", EDITION)
    eye = c.read(EYE / "source.json", TRAIN_EYE)
    for k in ["TextVQA_0.5.1_train.json", "TextVQA_0.5.1_val.json"]:
        c.check(f.DATA / k, ed["sources"][k]["sha256"])
    if pictures:
        c.check(IMAGE_FILE, ed["sources"][IMAGE_FILE.name]["sha256"])
        fetch.authenticate()
    return stamp, eye


def inventory(tag):
    if tag not in POOL:
        raise KeyError(tag)
    return W / f"inputs-{tag}.jsonl.gz"


def pub():
    return A / "population.json"


def evidence(pin):
    pop = c.read(pub(), pin)
    c.verify(pop["bindings"])
    return pop


def load(tag, pop):
    return list(c.consume(inventory(tag), pop["files"][tag]))


def bodies(with_photo=True):
    names = ["id", "dataset_name", "question", "type"] + (
        ["image"] if with_photo else []
    )
    for fi, k in enumerate(fetch.paths()):
        data = pq.ParquetFile(W / k)
        at = 0
        for batch in data.iter_batches(batch_size=16, columns=names, use_threads=False):
            if batch.schema.names != names:
                raise ValueError("Unexpected source projection")
            for record in batch.to_pylist():
                task = record["type"]
                if task in TASKS:
                    q = record["question"]
                    raw = record["image"]["bytes"] if with_photo else None
                    yield (
                        dict(
                            id=record["id"],
                            dataset=record["dataset_name"],
                            task=task,
                            split=TASKS[task],
                            question=q,
                            file=fi,
                            offset=at,
                        ),
                        raw,
                    )
                at += 1
        if at != data.metadata.num_rows:
            raise ValueError(k)


def image(raw):
    if not isinstance(raw, bytes):
        raise ValueError("No image bytes")
    with Image.open(BytesIO(raw)) as src:
        # The only source over 64 MP in the authenticated edition is an
        # 83,141,736-pixel JPEG. Keep it intact and retain Pillow's limit.
        if src.width * src.height > 84_000_000:
            raise ValueError("Over 84M input pixels")
        return ImageOps.exif_transpose(src).convert("RGB")


def identify(row, photo, raw):
    if not isinstance(row["question"], str):
        raise ValueError("Missing question")
    row.update(raw=c.digest(raw), rgb=ink.visual_hash(photo), size=list(photo.size))


def lines(which):
    # The official TextVQA files pack questions and annotations in one JSON.
    # Keep only the named public inputs and discard all other fields immediately.
    return [
        dict(
            id=z["question_id"],
            image_id=z["image_id"],
            question=z["question"],
            member="train_images/" + z["image_id"] + ".jpg",
            size=[z["image_width"], z["image_height"]],
            task="TextVQA",
            split="train" if which == "train" else "text",
        )
        for z in photos.read_questions(which)
    ]


def seen(rows):
    return {r["rgb"] for r in rows}


def identities(rows):
    return {c.identity(r["question"]) for r in rows}


def earlier(eyes, photoset):
    from research.visual_dialogue import corpus, prepare
    from research.ink_prediction import study as prior

    def turns(part, source):
        p = c.closed("planes-" + part + ".json", source)
        name = "turns.jsonl.gz"
        return c.consume(prepare.files(part) / name, p["files"][name])

    pages = set()
    questions = set()
    linked = set()
    for i, (q, r) in enumerate(
        zip(corpus.training(prior.TRAIN), turns("fit", prior.FIT), strict=True)
    ):
        if r["row"] != i:
            raise ValueError("Prior order changed")
        ask = c.identity(q["question"])
        questions.add(ask)
        for plane in r["student"]["planes"]:
            pages.add(plane["rgb"])
            linked.add((plane["rgb"], ask))
    if i + 1 != 32768:
        raise ValueError("Incomplete reader archive")
    old = {
        p["rgb"]
        for r in turns("panel", prior.REPLAY)
        for turn in r["variants"].values()
        for p in turn["planes"]
    }
    new = {
        p["rgb"]
        for p in c.consume(
            W.parent / "glyph-reentry" / "train.jsonl.gz",
            eyes["files"]["train.jsonl.gz"],
        )
    }
    location = photos.data("train", photoset)
    return dict(
        writer=pages,
        writer_questions=questions,
        writer_both=linked,
        earlier_images=old,
        eye=new,
        location=seen(location),
        location_questions=identities(location),
    )


def describe(rows, keys, singles):
    q = identities(rows)
    p = seen(rows)
    both = {(r["rgb"], c.identity(r["question"])) for r in rows}
    hits = {}
    for key, items in keys.items():
        pool = both if key.endswith("_both") else q if key.endswith("_questions") else p
        hits[key] = len(items & pool)
    n = Counter(row["task"] for row in rows)
    sources = Counter(row.get("dataset", "textvqa") for row in rows)
    return dict(
        n=len(rows),
        tasks=dict(n),
        sources=dict(sources),
        rgb=len(p),
        distinct_questions=len(q),
        distinct_pairs=len(both),
        overlap=hits,
        locations=sum(r["split"] == "text" and r["id"] in singles for r in rows),
        max_questions_per_image=max(Counter(r["rgb"] for r in rows).values()),
        max_question_length=max(len(r["question"]) for r in rows),
        max_pixels=max(r["size"][0] * r["size"][1] for r in rows),
    )


def text_photo(z, row, cache):
    k = row["member"]
    if k not in cache:
        raw = z.read(k)
        identify(row, photos.decode(raw, row["size"]), raw)
        cache[k] = {k: row[k] for k in ("raw", "rgb", "size")}
    elif cache[k]["size"] != row["size"]:
        raise ValueError("Dimensions differ")
    else:
        row.update(cache[k])


def corpus(stamp):
    rows = {k: [] for k in POOL}
    for r, raw in bodies():
        identify(r, image(raw), raw)
        rows[r["split"]].append(r)
    if len(rows["cn"]) != 600 or len(rows["en"]) != 1400:
        raise ValueError("Unexpected tasks")
    if len({(r["file"], r["offset"]) for k in ("en", "cn") for r in rows[k]}) != 2000:
        raise ValueError("Duplicate archive address")
    heldids = set()
    with ZipFile(IMAGE_FILE) as z:
        cache = {}
        for row in lines("val"):
            text_photo(z, row, cache)
            heldids.add(row["image_id"])
            rows["text"].append(row)
        if len(heldids) != 3166 or len(rows["text"]) != 5000:
            raise ValueError("Missing TextVQA")
        dev = {r["id"]: r["rgb"] for r in rows["text"]}
        singles = photos.data("validation", stamp)
        if len(singles) != 1584 or any(dev[v["id"]] != v["rgb"] for v in singles):
            raise ValueError("Different validation bytes")
        block = set.union(*(seen(rows[k]) for k in ("text", "en", "cn")))
        cohort = lines("train")
        if len(cohort) != 34602:
            raise ValueError("Training file changed")
        cohort.sort(key=lambda r: c.digest("reconsider/train/" + str(r["id"])))
        excluded = Counter()
        for r in cohort:
            if r["image_id"] in heldids:
                excluded["id"] += 1
                continue
            text_photo(z, r, cache)
            if r["rgb"] in block:
                excluded["rgb"] += 1
                continue
            rows["train"].append(r)
            if len(rows["train"]) == 8192:
                break
    if len(rows["train"]) != 8192 or seen(rows["train"]) & block:
        raise ValueError("Ineligible fit set")
    for part in POOL:
        for i, r in enumerate(rows[part]):
            r["ordinal"] = i
            if r["split"] != part:
                raise ValueError("Split identity")
    return rows, dict(excluded), {r["id"] for r in singles}


def save_once(path, rows):
    if not path.exists():
        return c.rows(path, rows)
    d = c.sha(path)
    if list(c.consume(path, d)) != rows:
        raise ValueError("Inconsistent partial manifest")
    return d


def main(plan):
    os.umask(0o077)
    t = c.start()
    if (
        plan != fetch.PLAN
        or os.getenv("CUDA_VISIBLE_DEVICES")
        or int(c.cost(t)["memory.max"]) > 12 << 30
    ):
        raise ValueError("Preconditions failed")
    if pub().exists():
        raise FileExistsError(pub())
    b = bind()
    stamp, eyes = verify()
    print("verified inputs", flush=True)
    data, excluded, singles = corpus(stamp)
    keys = earlier(eyes, stamp)
    results = {}
    files = {}
    for tag in POOL:
        records = data[tag]
        results[tag] = describe(records, keys, singles)
        keys[tag] = seen(records)
        keys[tag + "_questions"] = identities(records)
        files[tag] = save_once(inventory(tag), records)
        print(tag, len(records), results[tag]["rgb"], flush=True)
    if any(results[k]["overlap"]["train"] for k in POOL[1:]):
        raise AssertionError
    c.verify(b)
    record = dict(
        stage="population",
        bindings=b,
        plan=plan,
        old=DEV,
        eye=TRAIN_EYE,
        edition=EDITION,
        tasks=TASKS,
        archives=fetch.paths(),
        counts=results,
        earlier={k: len(v) for k, v in keys.items()},
        excluded=excluded,
        files=files,
        cost=c.cost(t),
    )
    print("population", c.save(pub(), record), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
