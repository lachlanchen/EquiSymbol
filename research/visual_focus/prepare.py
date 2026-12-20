"""Optical learning data. The book's answer sequence is never a training label here."""

import random
from collections import Counter
import sys
import numpy as np
from equisymbol.visual_dialogue import ink, spot_ink
from .choose import c, vl, v
from . import choose as d, questions as q

GRID = d.W / "training.npz"
INDEX = d.W / "training.jsonl.gz"
PUBLIC = d.E / "training.json"
FILES = (
    d.R / "questions.py",
    d.R / "prepare.py",
    "equisymbol/visual_dialogue/spot_ink.py",
)


def pins(pin):
    info = d.verify(pin)
    return {**info["bindings"], str(d.SOURCE): pin, **c.pins(FILES)}


def make(r, rng, historical):
    name = r["title"]
    choices = r["questions"]
    sign = r["pool"] == "sign"
    for i in range(8 if sign else 4):
        subject = None
        serif = bool(rng.getrandbits(1))
        damage = rng.randint(1, 31) if rng.random() < 0.8 else 0
        width = 928
        zh = (i % 3 != 0) if sign else (i % 2 == 1)
        if i < 2 and (not sign or choices[i]["text"].count(name) == 1):
            old = choices[i]
            s = old["text"]
            pos = s.index(name) if sign else None
            original = True
            zh = bool(old["zh"])
            if i == 0:
                serif = old["serif"]
                damage = old["damage"]
        else:
            original = False
            s, pos = q.format_new(name, sign, zh, rng)
            if sign and i == 7:
                subject = historical
            if i in (3, 4):
                width = rng.choice((512, 648, 800, 928))
        photo, point = q.imprint(s, serif, damage, pos, subject, width)
        if original and i == 0:
            assert ink.visual_hash(photo) == old["question"]
        yield (
            spot_ink.sample(photo),
            dict(
                family=r["family"],
                ordinal=r["ordinal"],
                variant=i,
                point=point,
                source=ink.visual_hash(photo),
                width=photo.width,
                height=photo.height,
                zh=bool(zh),
                serif=serif,
                damage=damage,
                wrap=width,
                prior=original,
                mode="word" if not sign else "inserted" if subject else "printed",
                inserted=subject.digest if subject else None,
            ),
        )


def archive(data, start, path, ledger):
    rng = random.Random(d.SEED)
    counts = Counter()
    rows = []
    masks = []
    offsets = [0]
    max_h = max_w = 0
    with v.library() as book:
        for i, row in enumerate(data):
            form = None
            if row["pool"] == "sign":
                table, _ = v.table(book, book.lookup(row["title"]))
                assert [k.ink.digest for k in table.rows] == row["rows"]
                form = rng.choice([k.ink for k in table.rows if k.field in v.STAGES])
            for image, record in make(row, rng, form):
                counts[record["mode"]] += 1
                rows.append(record)
                masks.append(image.ravel())
                offsets.append(offsets[-1] + image.size)
                max_h = max(max_h, image.shape[0])
                max_w = max(max_w, image.shape[1])
            if (i + 1) % 512 == 0:
                print(
                    i + 1,
                    len(rows),
                    dict(counts),
                    round(c.cost(start)["wall_s"], 1),
                    flush=True,
                )
    arrays = dict(
        raw=np.concatenate(masks),
        offsets=np.array(offsets, np.int64),
        centres=np.asarray([r["point"] or [-1, -1] for r in rows], np.float32),
        wh=np.asarray([[r["width"], r["height"]] for r in rows], np.int32),
    )
    del masks
    grid = c.install(path, lambda fd: np.savez(fd, **arrays))
    log = c.rows(ledger, rows)
    return dict(
        files=dict(training=grid, photos=log),
        counts=counts,
        rows=len(rows),
        families=len(data),
        sizes=[max_w, max_h],
        bytes=path.stat().st_size,
        order=c.digest(c.orjson.dumps([r["source"] for r in rows])),
        typeset=sum(r["prior"] for r in rows),
        damaged=sum(bool(r["damage"]) for r in rows),
        chinese=sum(r["zh"] for r in rows),
        serif=sum(r["serif"] for r in rows),
    )


def run(pin):
    start = c.start()
    files = pins(pin)
    rows = vl.source(d.SHELF, "fit")
    data = archive(rows, start, GRID, INDEX)
    assert data["families"] == 4096 and data["rows"] == 24576
    result = dict(bindings=files, source=pin, **data, cost=c.cost(start))
    print("sealed", c.save(PUBLIC, result), data["counts"], result["cost"], flush=True)


def verify(pin):
    data = c.read(PUBLIC, pin)
    if data["bindings"] != pins(data["source"]):
        raise ValueError("Changed product")
    c.check(GRID, data["files"]["training"])
    c.check(INDEX, data["files"]["photos"])
    return data


if __name__ == "__main__":
    run(*sys.argv[1:])
