"""Fit partition only. The held source projection supplies an overlap check, never a label."""

from __future__ import annotations
from collections import Counter
import random
import sys

import numpy as np

from research.visual_focus import fit as focus
from equisymbol.visual_dialogue import spot_ink, visual_order as model, ink
from . import choose as d, language as lang
from .choose import c, pages, v, vl, history

METHOD = d.E / "method.md"
TRAINING = d.E / "training.json"
INPUTS = d.W / "training.npz"
LOG = d.W / "training.jsonl.gz"
ORIGINAL = "54d0ace281225cb442fd5c48a1d542df6d2dff044a8f819a2632a17a3d5cd953"
TRAIN = 49152
TABLES = 4096


def pins(method, source, parent):
    c.check(METHOD, method)
    info = focus.verify(parent)
    corpus = c.read(d.OUT, source)
    assert corpus["bindings"] == d.pins() and corpus["eligible"]
    files = {
        **info["bindings"],
        **corpus["bindings"],
        str(d.OUT): source,
        str(focus.FIT): parent,
        str(METHOD): method,
        str(history.SOURCE): ORIGINAL,
        **c.pins(
            [
                d.R / "prepare.py",
                d.R / "language.py",
                c.M / "visual_order.py",
                focus.d.R / "questions.py",
            ]
        ),
    }
    c.verify(files)
    return files


def strips(r, book):
    catalogue = book.lookup(r["title"])
    if catalogue is None or r["family"] != catalogue.group:
        raise ValueError("Family mismatch")
    table, _ = v.table(book, catalogue)
    assert [g.ink.digest for g in table.rows] == r["rows"]
    for shorten in (False, True):
        tmp = pages.study(table, str(d.SEED) + "/" + r["rank"], shorten)
        target = pages.positions(tmp)
        image, boxes = tmp.render()
        cap = model.labels(image, boxes)
        if np.min(cap.max((1, 2))) == 0 or len(set(target)) != len(target):
            raise ValueError("Empty printed label or repeated address")
        yield cap, target, ink.visual_hash(image)


def example(r, j, rng):
    sign = r["pool"] == "sign"
    for _ in range(100):
        if j < 4:
            s, p, label = lang.negative(r, j, rng)
        else:
            assert sign
            s, p, label = lang.positive(r["title"], j % 2, j // 2 % 2, rng)
        serif = bool(rng.getrandbits(1))
        damage = rng.randint(1, 31) if rng.random() < 0.8 else 0
        width = (
            928 if rng.random() < 0.8 or len(s) > 94 else rng.choice((544, 704, 848))
        )
        if not ink.supported(s, serif):
            continue
        if sign and s[p] != r["title"]:
            raise ValueError("Misplaced focus")
        try:
            image, point = lang.questions.imprint(s, serif, damage, p, width=width)
            src = spot_ink.sample(image)
        except ValueError as e:
            if str(e).startswith(
                ("Focus expects a compact", "Use a shorter", "Use more compact")
            ):
                continue
            raise
        return (
            src,
            dict(
                family=r["family"],
                rank=r["rank"],
                i=j,
                printed=c.digest(s),
                question=ink.visual_hash(image),
                label=label,
                point=point,
                wh=image.size,
                serif=serif,
                damage=damage,
                wrap=width,
            ),
            s,
        )
    raise ValueError("Could not print a fitting example")


def excluded(rows, held):
    overlap = {}
    for field in ("title", "family"):
        prior = {r[field] for r in rows}
        shared = prior & {r[field] for r in held}
        if shared:
            raise ValueError(f"Seen {field}")
        overlap[field] = len(shared)
    pairs = [q for r in held for q in r["questions"]]
    return (
        overlap,
        {lang.normalize(q["text"]) for q in pairs},
        {q["question"] for q in pairs},
    )


def build(method, source, parent):
    start = c.start()
    if any(f.exists() for f in (TRAINING, INPUTS, LOG)):
        raise FileExistsError(TRAINING)
    files = pins(method, source, parent)
    rows = vl.source(history.LIB, "fit")
    assert Counter(x["pool"] for x in rows) == {"sign": 2048, "word": 2048}
    overlap, strings, photos = excluded(
        rows, d.inputs(source) + history.inputs(ORIGINAL)
    )
    rng = random.Random(d.SEED)
    index = []
    images = []
    offsets = [0]
    strips_by_shape = {}
    table_rows = []
    written = []
    snapshots = []
    with v.library() as book:
        for i, r in enumerate(rows):
            sign = r["pool"] == "sign"
            if sign:
                for caps, target, photo in strips(r, book):
                    names = [
                        strips_by_shape.setdefault(
                            x.tobytes(), len(strips_by_shape) + 1
                        )
                        for x in caps
                    ]
                    assert len(names) <= 9 and len(target) <= 6
                    table_rows.append(names + [0] * (9 - len(names)))
                    written.append(target + [0] * (6 - len(target)))
                    snapshots.append(
                        dict(
                            photo=photo,
                            title=c.digest(r["title"]),
                            n=len(names),
                            size=len(target),
                        )
                    )
            for j in range(20 if sign else 4):
                image, meta, s = example(r, j, rng)
                if lang.normalize(s) in strings or meta["question"] in photos:
                    raise ValueError("Fitting question in a reserved group")
                images.append(image.ravel())
                offsets.append(offsets[-1] + image.size)
                index.append(meta)
            if (i + 1) % 128 == 0:
                print(
                    i + 1,
                    len(images),
                    offsets[-1],
                    round(c.cost(start)["wall_s"], 1),
                    flush=True,
                )
    assert len(table_rows) == TABLES and len(index) == TRAIN
    count = Counter(x["label"] for x in index)
    assert len(set(count.values())) == 1 and len(count) == 3
    arrays = dict(
        offsets=np.array(offsets, dtype=np.int64),
        wh=np.array([x["wh"] for x in index], dtype=np.int32),
        centres=np.array([x["point"] or (-1, -1) for x in index], dtype=np.float32),
        labels=np.array([x["label"] for x in index], dtype=np.int64),
        raw=np.concatenate(images),
        tiles=np.stack(
            [
                np.zeros(model.ROW_SHAPE, np.uint8),
                *(
                    np.frombuffer(b, np.uint8).reshape(model.ROW_SHAPE)
                    for b in strips_by_shape
                ),
            ]
        ),
        tables=np.array(table_rows, np.int64),
        orders=np.array(written, np.int64),
    )
    del images
    c.verify(files)
    hashes = dict(
        data=c.install(INPUTS, lambda stream: np.savez(stream, **arrays)),
        ledger=c.rows(LOG, index),
        snapshots=c.rows(d.W / "tables.jsonl.gz", snapshots),
    )
    result = dict(
        method=method,
        source=source,
        parent=parent,
        bindings=files,
        files=hashes,
        examples=len(index),
        inclusion=Counter(map(lambda k: k["size"], snapshots)),
        routes=count,
        tables=TABLES,
        stages=int((arrays["orders"] > 0).sum()),
        apertures=len(strips_by_shape),
        observations=int((arrays["tables"] > 0).sum()),
        subjects=len(rows),
        distinct_questions=len({i["printed"] for i in index}),
        distinct_photos=len({i["question"] for i in index}),
        groups=dict(**overlap, photo=0, string=0),
        damage=sum(bool(i["damage"]) for i in index),
        bytes=INPUTS.stat().st_size,
        cost=c.cost(start),
    )
    print("sealed", c.save(TRAINING, result), result["cost"], flush=True)


def checked(pin):
    t = c.read(TRAINING, pin)
    if t["bindings"] != pins(t["method"], t["source"], t["parent"]):
        raise ValueError("Incorrect fitting material")
    for f, key in (
        (INPUTS, "data"),
        (LOG, "ledger"),
        (d.W / "tables.jsonl.gz", "snapshots"),
    ):
        c.check(f, t["files"][key])
    return t


if __name__ == "__main__":
    build(*sys.argv[1:])
