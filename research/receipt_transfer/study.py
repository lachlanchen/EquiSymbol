"""Addressed sources for learning photographed money fields."""

from pathlib import Path
from hashlib import sha256
from io import BytesIO
import os
import struct

from PIL import Image, ImageOps

from research.amount_reader import study as cord
from research.paired_fields import download
from research.visual_dialogue import common as c

A = c.BASE / "receipt-transfer"
W = c.HOME / "receipt-transfer"
R = Path("research/receipt_transfer")
M = Path("equisymbol/visual_dialogue")
PLAN = "e20709c395b592813f71080728c05852759b101047f0812a3f57ae6f3374ae18"
SOURCES = "3b8bb161d052be2ec38b5b26551a99a9fb6cb0d1e18c2e26b17ecefba3f26a99"
RECOUNT = "90a115646e887ed9812b18a1472de8e57a8f3990206e18581addc4bebe86a96a"
OLD = "68788ee35fc660a142306efe3482d99addb2014d60125770f52fa81bfe26dbf0"
SEED = 30261232
META = "sources.jsonl.gz"


def path(stage):
    return A / (stage + ".json")


def photo(raw):
    with Image.open(BytesIO(raw)) as im:
        assert im.n_frames == 1 if hasattr(im, "n_frames") else True
        return ImageOps.exif_transpose(im).convert("RGB")


def rgb(im):
    assert im.mode == "RGB"
    return sha256(struct.pack("<II", *im.size) + im.tobytes()).hexdigest()


def begin(stage, *pins, gpu=False):
    os.umask(0o077)
    t = c.start()
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        W.stat().st_uid == os.getuid()
        and not W.stat().st_mode & 0o077
        and not W.is_symlink()
    )
    assert int(c.cost(t)["memory.max"]) <= (20 if gpu else 11) << 30
    assert os.environ.get("CUDA_VISIBLE_DEVICES") in (("0",) if gpu else ("", "-1"))
    assert not path(stage).exists()
    b = c.pins(
        [
            c.check(A / "protocol.md", PLAN),
            R / "__init__.py",
            R / "study.py",
            c.check(c.BASE / "paired-fields/sources.json", SOURCES),
            c.check(c.BASE / "detector-transfer/recount.json", RECOUNT),
            c.check(cord.address("source"), OLD),
            cord.R / "study.py",
            Path("research/paired_fields/download.py"),
            Path("research/visual_dialogue/common.py"),
            *pins,
        ]
    )
    return t, b


def read(stage, pin):
    doc = c.read(path(stage), pin)
    c.verify(doc["bindings"])
    assert doc["stage"] == stage and doc["bindings"][str(A / "protocol.md")] == PLAN
    return doc


def finish(stage, t, b, **data):
    c.verify(b)
    h = c.save(path(stage), dict(stage=stage, bindings=b, cost=c.cost(t), **data))
    read(stage, h)
    print(stage, h, flush=True)


def cord_rows(split):
    assert split in ("train", *cord.FOLDS)
    doc = c.read(cord.address("source"), OLD)
    return [r for r in c.consume(cord.ROSTER, doc["roster"]) if r["split"] == split]


def split_rows(pin, subset):
    doc = read("reserve", pin)
    assert subset in ("learn", "report")
    data = [r for r in c.consume(W / META, doc["sources"]) if r["subset"] == subset]
    assert len(data) == doc["counts"][subset]["planes"]
    return data


def stream(pin, subset, columns=("image",)):
    import pyarrow.parquet as pq

    rows = split_rows(pin, subset)
    assert len(columns) == len(set(columns)) and list(columns)[0] == "image"
    if subset == "report" and columns != ("image",):
        raise PermissionError("Use the joint grading guard")
    file = pq.ParquetFile(download.corpus("train"))
    index = 0
    seen = 0
    for batch in file.iter_batches(
        batch_size=4, use_threads=False, columns=list(columns)
    ):
        for data in batch.to_pylist():
            if seen < len(rows) and index == rows[seen]["ordinal"]:
                meta = rows[seen]
                raw = data.pop("image")["bytes"]
                assert c.digest(raw) == meta["source"]
                yield meta, raw, data
                seen += 1
            index += 1
    assert seen == len(rows)
