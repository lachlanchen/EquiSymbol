"""Print sources without labels. Match training positions only after making the page."""

from collections import Counter
from pathlib import Path
from functools import lru_cache
import os
import sys
from tempfile import TemporaryDirectory
import zlib

import numpy as np
import torch
from equisymbol import setup_reader
from equisymbol.visual_dialogue import prompt, ink
from radial.ilm.tokens import partner_bytes
from research.visual_dialogue import learn, blocks
from . import paper, sources
from .study import R, W, M, CACHE, SEED, c, rank, start, publish, bindings, receipt

OUT = CACHE / "images"
MEM = CACHE / "states"
# The two answers, the unrelated page and the source are identical for all arms.
ASK = {
    "en": "Copy the shortest continuous fragment of the page that answers the question. Return only that fragment. ",
    "zh": "只用原文中能回答问题的最短连续片段作答，不要解释。",
    "es": "Copia solamente el fragmento continuo más breve de la página que responda a la pregunta. ",
    "de": "Gib nur die kürzeste zusammenhängende Textstelle wieder, die die Frage beantwortet. ",
}
CODE = (
    M / "prompt.py",
    M / "ink.py",
    "equisymbol/setup_reader.py",
    "radial/stream_visual_slots.py",
    "equisymbol/visual_trace.py",
    c.R / "blocks.py",
    c.R / "learn.py",
    R / "project.py",
)


def unroll(u):
    return u.float().sub_(127.5).div_(127.5)


class Store:
    def __init__(self, proc, f):
        self.proc = proc
        self.f = f
        self.index = {}
        self.count = Counter()

    def save(self, im, limit):
        h = ink.visual_hash(im)
        if (limit, h) not in self.index:
            pl = prompt.Plane.prepare(self.proc, im, limit)
            u = pl.values.add(1).mul_(127.5).round_().byte()
            if not torch.equal(unroll(u), pl.values):
                raise ArithmeticError("Compression changed the optical input")
            blob = zlib.compress(u.numpy().tobytes(), 1)
            rec = dict(
                offset=self.f.tell(),
                length=len(blob),
                rgb=h,
                size=im.size,
                grid=pl.grid,
                n=pl.length,
            )
            self.f.write(blob)
            self.index[limit, h] = rec
            self.count[pl.length] += 1
        return self.index[limit, h]

    def turn(self, parts, *images):
        ids = prompt.script(self.proc.tokenizer, parts, [p["n"] for p in images])
        return dict(ids=ids, planes=images)


def picture_page(doc, is_train):
    return paper.draw(doc["page"], doc["lang"], is_train, doc["key"])


def picture_question(doc, q, is_train):
    return paper.draw(q["ask"], doc["lang"], is_train, rank("question", q["id"]))


def train(rows, store, codec):
    for i, doc in enumerate(rows):
        sheet = picture_page(doc, True)
        page = store.save(sheet.image, prompt.PAGE)
        for slot, q in enumerate(doc["questions"]):
            photo = store.save(picture_question(doc, q, True).image, prompt.ASK)
            code, target = paper.targets(
                sheet, page["grid"], doc["page"], q["sites"][0], codec
            )
            if not 1 <= len(code) <= 24 or len(code) != len(target):
                raise ValueError("Incorrect training length")
            for mode in ("photo", "typed"):
                im = mode == "photo"
                sample = store.turn(
                    prompt.roles(q["ask"], True, im), page, *([photo] if im else [])
                )
                yield dict(
                    row=4 * i + 2 * slot + int(not im),
                    id=q["id"],
                    key=doc["key"],
                    mode=mode,
                    student=sample,
                    y=code + (prompt.END,),
                    locations=target,
                )
        if (i + 1) % 256 == 0:
            print("train", i + 1, len(store.index), store.f.tell(), flush=True)


def test(rows, store):
    pages = {
        doc["key"]: store.save(picture_page(doc, False).image, prompt.PAGE)
        for doc in rows
    }
    assert len(pages) == len(rows)
    for i, doc in enumerate(rows):
        key = doc["key"]
        if doc["donor"] == key:
            raise ValueError("Page was not exchanged")
        page = pages[key]
        donor = pages[doc["donor"]]
        for slot, q in enumerate(doc["questions"]):
            if set(q) != {"id", "ask"}:
                raise ValueError("Answer data on evaluation input")
            photo = store.save(picture_question(doc, q, False).image, prompt.ASK)
            pict = prompt.roles(q["ask"], True, True)
            variants = dict(
                photo=store.turn(pict, page, photo),
                exchanged=store.turn(pict, donor, photo),
                typed=store.turn([None, q["ask"]], page),
                instructed=store.turn([None, ASK[doc["lang"]] + q["ask"]], page),
                text=store.turn([prompt.direct(q["ask"], doc["page"])]),
            )
            yield dict(
                row=2 * i + slot,
                id=q["id"],
                key=key,
                lang=doc["lang"],
                variants=variants,
            )
        if (i + 1) % 64 == 0:
            print("test", i + 1, len(store.index), flush=True)


def shape(rows):
    return learn.ceiling(max(len(r["student"]["ids"]) + len(r["y"]) - 1 for r in rows))


def schedule(rows):
    """Adjacent pairs see the same question, either photographed or typed."""
    if len(rows) % 16 or not rows:
        raise ValueError("Incomplete updates")
    count = len(rows) // 2
    widths = [shape(rows[i : i + 2]) for i in range(0, len(rows), 2)]
    order = np.random.Generator(np.random.PCG64(SEED))
    perm = order.permutation(count).tolist()
    steps = []
    for k in range(0, count, 256):
        window = sorted(perm[k : k + 256], key=lambda n: widths[n])
        for j in range(0, len(window), 8):
            groups = []
            cur = []
            height = actions = 0
            for n in window[j : j + 8]:
                i = 2 * n
                h = widths[n]
                amount = len(rows[i]["y"]) + len(rows[i + 1]["y"])
                if rows[i]["id"] != rows[i + 1]["id"] or h > 2048 or amount > 384:
                    raise ValueError("Invalid pair or array size")
                if (len(cur) + 2) * max(height, h) > 4096 or actions + amount > 384:
                    groups.append(cur)
                    cur = []
                    height = actions = 0
                cur.extend([i, i + 1])
                height = max(h, height)
                actions += amount
            steps.append(groups + [cur])
    return [steps[i] for i in order.permutation(len(steps))]


def epochs(length):
    """Read each cache shard once per epoch, including a short terminal shard."""
    first = list(range(0, length, blocks.STRIDE))
    return [
        first,
        np.random.Generator(np.random.PCG64(SEED + 1)).permutation(first).tolist(),
    ]


def width_summary(rows, steps):
    assert sorted(i for step in steps for g in step for i in g) == list(
        range(len(rows))
    )
    batches = [(t, j, g) for t, s in enumerate(steps) for j, g in enumerate(s)]
    assert all(sum(map(len, s)) == 16 for s in steps)
    positions = [shape([rows[i] for i in g]) * len(g) for t, j, g in batches]
    answers = [sum(len(rows[i]["y"]) for i in g) for t, j, g in batches]
    return dict(
        steps=len(steps),
        batches=len(batches),
        decisions=sum(answers),
        padded_positions=sum(positions),
        max_positions=max(positions),
        max_labels=max(answers),
        trial=[
            list(batches[k][:2])
            for k in [0, int(np.argmax(positions)), int(np.argmax(answers))]
        ],
        sequence=blocks.manifest(0, steps),
        epochs=epochs(len(steps)),
    )


def processor():
    from transformers import AutoProcessor

    meta = setup_reader.release()
    for spec in meta["files"]:
        if spec["file"] != "model.safetensors":
            c.check(setup_reader.base.ROOT / spec["file"], spec["sha256"])
    return AutoProcessor.from_pretrained(setup_reader.base.ROOT, local_files_only=True)


def material(src, key):
    return list(c.consume(W / (key + ".jsonl.gz"), src["private"][key]))


def project(pin):
    tick = start("projection")
    if OUT.exists():
        raise FileExistsError(OUT)
    src = receipt("sources", pin)
    if src["fonts"] != sources.atlas():
        raise ValueError("Fonts changed")
    code = bindings(*CODE)
    torch.set_num_threads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    proc = processor()
    with TemporaryDirectory(dir=CACHE) as tmp:
        d = Path(tmp) / "images"
        d.mkdir()
        with (d / "pictures").open("xb") as f:
            store = Store(proc, f)
            rows = list(train(material(src, "training"), store, partner_bytes()))
            if len(rows) != 8 * src["pairs_per_language"]:
                raise ArithmeticError("Missing training pages")
            summary = width_summary(rows, schedule(rows))
            panel = list(test(material(src, "panel"), store))
            if len(panel) != 2 * len(src["exams"]):
                raise ArithmeticError("Missing questions")
        files = {
            "training.jsonl.gz": c.rows(d / "training.jsonl.gz", rows),
            "panel.jsonl.gz": c.rows(d / "panel.jsonl.gz", panel),
            "pictures": c.sha(d / "pictures"),
        }
        data = dict(
            bindings=code,
            sources=pin,
            training=len(rows),
            held=len(panel),
            files=files,
            images=len(store.index),
            legacy=setup_reader.base.PIN,
            bytes=(d / "pictures").stat().st_size,
            grid_range=[min(store.count), max(store.count)],
            schedule=summary,
            physical_choices=sum(len(r["locations"]) for r in rows),
        )
        d.rename(OUT)
    publish("projection", data, tick)


class Bank:
    def __init__(self, pin, part="training"):
        if part not in ("training", "panel"):
            raise ValueError(part)
        self.meta = receipt("projection", pin)
        self.src = receipt("sources", self.meta["sources"])
        f = part + ".jsonl.gz"
        self.rows = list(c.consume(OUT / f, self.meta["files"][f]))
        if [r["row"] for r in self.rows] != list(range(len(self.rows))):
            raise ValueError("Mismatched row sequence")
        self.fd = None
        self._get = lru_cache(maxsize=16)(self.load)
        if part == "training":
            self.steps = schedule(self.rows)
            if width_summary(self.rows, self.steps) != self.meta["schedule"]:
                raise ValueError("Inconsistent update order")

    def __enter__(self):
        self.fd = os.open(
            c.check(OUT / "pictures", self.meta["files"]["pictures"]), os.O_RDONLY
        )
        return self

    def __exit__(self, *args):
        self._get.cache_clear()
        if self.fd is not None:
            os.close(self.fd)
        self.fd = None

    def load(self, off, size):
        data = zlib.decompress(os.pread(self.fd, size, off))
        return unroll(
            torch.frombuffer(bytearray(data), dtype=torch.uint8).view(-1, 1536)
        )

    def prompt(self, r):
        planes = tuple(
            prompt.Plane(self._get(x["offset"], x["length"]), tuple(x["grid"]))
            for x in r["planes"]
        )
        if any(p.values.shape != (p.length * 4, 1536) for p in planes):
            raise ValueError("Inconsistent projection")
        return prompt.Prompt(tuple(r["ids"]), planes)


if __name__ == "__main__":
    project(*sys.argv[1:])
