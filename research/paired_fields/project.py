"""Prepare lossless prompt tensors from the messages, with no test labels."""

from collections import Counter
from functools import lru_cache
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from radial.ilm.tokens import partner_bytes
from radial.stream_folio import Glyph
from equisymbol.visual_dialogue import sheet, mixed, prompt
from research.follow_ink import project as base
from research.visual_dialogue import blocks
from . import messages, sources
from .study import R, M, STORE, SEED, LIMIT, c, pages, begin, close, plan, read

OUT = STORE / "images"
MEM = STORE / "prefix"
FILES = (
    *base.CODE,
    R / "messages.py",
    c.BASE / "paired-fields" / "requests.md",
    R / "project.py",
    R / "sources.py",
    pages.R / "sources.py",
    pages.R / "paper.py",
    M / "mixed.py",
    M / "sheet.py",
    M / "reading.py",
    "radial/stream_folio.py",
    "radial/ilm/tokens.py",
    "radial/stream_actions.py",
    "radial/stream_tape.py",
    "radial/stream_raster.py",
    "models/glyph-stream/tiles/manifest.json",
    "models/glyph-stream/tiles/palette.bin",
)


def groups(src, part):
    if part not in ("training", "panel"):
        raise ValueError(part)
    data = list(c.consume(sources.BANK / (part + ".jsonl.gz"), src["files"][part]))
    if part == "training":
        if sources.stamp(data) != src[part]:
            raise ValueError("Changed fit enrollment")
    elif data != src[part]:
        raise ValueError("Changed source enrollment")
    return data


def originals(src, fit, proc, audit=None):
    """Assemble from authenticated language prompts and original picture bytes."""
    part = "training" if fit else "panel"
    scans = {
        a["ordinal"]: (a, b) for a, b in sources.records("train" if fit else "test")
    }
    docs = {d["key"]: d for d in sources.passages(part)}
    for i, g in enumerate(groups(src, part)):
        photos, qs = [], []
        for item in g["images"]:
            if g["topic"] == "passage":
                doc = docs[item["key"]]
                if (
                    item["questions"] != [q["id"] for q in doc["questions"]]
                    or doc["lang"] != g["lang"]
                ):
                    raise ValueError("Misdirected page")
                qs.append([q["ask"] for q in doc["questions"]])
                im = base.picture_page(doc, fit).image
            else:
                addr, blob = scans[item["ordinal"]]
                if not addr.items() <= item.items():
                    raise ValueError("Missing or misidentified scan")
                detail = {}
                photos.append(sheet.inline(proc, blob, details=detail))
                if (
                    audit is not None
                    and audit.setdefault(item["rgb"], detail) != detail
                ):
                    raise ValueError("Same physical address changed size")
                continue
            photos.append(Glyph.from_image(im))
        yield i, g, tuple(qs), tuple(photos)


def message(proc, pieces, order, compare=False):
    """Recover the visible text and retain both complete inline pictures."""
    q = mixed.splice(*pieces)
    parts = mixed.runs(q)
    if parts != pieces:
        raise ValueError("Anonymous stream round trip failed")
    t = proc.tokenizer
    pre, (left, right), post = mixed.surround(t)
    ids = list(pre)
    photos = iter(order)
    for item in parts:
        if isinstance(item, str):
            ids.extend(mixed.codes(t, item))
        else:
            ids.extend([left] + [prompt.IMAGE_ID] * next(photos)["n"] + [right])
    ids.extend(post)
    if not len(ids) <= prompt.MAX_PREFIX or ids.count(prompt.IMAGE_ID) != sum(
        x["n"] for x in order
    ):
        raise ValueError("Unrepresentable prompt")
    if compare:
        full = mixed.plan(proc, q)
        if (
            full.route != "inline"
            or full.target.ids != tuple(ids)
            or [p.grid for p in full.target.planes] != [p["grid"] for p in order]
        ):
            raise ArithmeticError("Public prompt disagrees with cached projection")
    return dict(ids=ids, planes=order)


def rows(src, store, fit, audit=None):
    codec = partner_bytes() if fit else None
    checked = set()
    for i, g, questions, images in originals(src, fit, store.proc, audit):
        planes = [store.save(mixed.rectangle(im), mixed.BUDGET // 2) for im in images]
        for view in messages.VIEWS:
            flag = g["topic"], g["lang"], view.ordinal
            req = messages.request(g, questions, images, view, fit)
            display = planes[::-1] if view.display else planes
            inputs = message(store.proc, req, display, flag not in checked)
            checked.add(flag)
            row = dict(
                row=8 * i + view.ordinal,
                key=g["key"],
                topic=g["topic"],
                lang=g["lang"],
                view=view.ordinal,
                student=inputs,
            )
            if fit:
                answer = view.target(g)
                y = tuple(codec.encode(answer)) + (prompt.END,)
                if (
                    not len(y) <= LIMIT
                    or max(y[:-1]) >= prompt.PAD
                    or b"".join(codec.words[j] for j in y[:-1]) != answer.encode()
                ):
                    raise ArithmeticError("Invalid training answer")
                row["y"] = y
            yield row
        if (i + 1) % 64 == 0:
            print(
                "training" if fit else "panel",
                i + 1,
                len(store.index),
                store.f.tell(),
                flush=True,
            )
    return len(checked)


def schedule(rows):
    if len(rows) % 8 or not rows:
        raise ValueError("Missing views")
    steps = []
    for i in range(0, len(rows), 8):
        part = rows[i : i + 8]
        if len({(r["key"], r["lang"]) for r in part}) != 1 or [
            r["view"] for r in part
        ] != list(range(8)):
            raise ValueError("Mixed groups or orders")
        step = []
        for j in range(i, i + 8, 2):
            if (
                base.shape(rows[j : j + 2]) > 2048
                or sum(len(r["y"]) for r in rows[j : j + 2]) > 192
            ):
                raise ValueError("Training view exceeds resource limit")
            step.append([j, j + 1])
        steps.append(step)
    return steps


def epochs(n):
    cols = list(range(0, n, blocks.STRIDE))
    return [
        cols,
        np.random.Generator(np.random.PCG64(SEED + 1)).permutation(cols).tolist(),
    ]


def summary(rows, steps):
    widths = [base.shape([rows[k] for k in g]) for step in steps for g in step]
    max_y = int(
        np.argmax([sum(len(rows[i]["y"]) for g in s for i in g) for s in steps])
    )
    return dict(
        micros=len(widths),
        requests=len(rows),
        groups=len(steps),
        positions=sum(widths) * 2,
        width=[min(widths), max(widths)],
        decisions=sum(len(r["y"]) for r in rows),
        trial=sorted({0, int(np.argmax(widths)) // 4, max_y}),
        epochs=epochs(len(steps)),
        sequence=blocks.manifest(0, steps),
    )


def detail(book):
    compact = [v for v in book.values() if v["compacted"]]
    return dict(
        unique=len(book),
        reduced=len(compact),
        above_limit=sum(v["source"] > 32_000_000 for v in compact),
        input_pixels=sum(v["source"] for v in compact),
        shown_pixels=sum(v["displayed"] for v in compact),
    )


def project(pin):
    tick = begin("projection")
    if OUT.exists():
        raise FileExistsError(OUT)
    src = read("sources", pin)
    if (
        base.sources.atlas()
        != c.read(pages.E / "sources.json", sources.PARAGRAPHS)["fonts"]
    ):
        raise ValueError("Page fonts changed")
    code = plan(*FILES)
    torch.set_num_threads(1)
    STORE.mkdir(exist_ok=True, parents=True)
    proc = base.processor()
    with TemporaryDirectory(dir=STORE) as tmp:
        d = Path(tmp) / "images"
        d.mkdir()
        with (d / "pictures").open("xb") as f:
            store = base.Store(proc, f)
            train_audit, test_audit = {}, {}
            train = list(rows(src, store, True, train_audit))
            test = list(rows(src, store, False, test_audit))
            assert not train_audit.keys() & test_audit.keys()
            if len(train) != 8192 or len(test) != 4216:
                raise ArithmeticError("Missing prompts")
            stats = summary(train, schedule(train))
            assert not any("y" in r for r in test)
        files = {
            "training.jsonl.gz": c.rows(d / "training.jsonl.gz", train),
            "panel.jsonl.gz": c.rows(d / "panel.jsonl.gz", test),
            "pictures": c.sha(d / "pictures"),
        }
        nbytes = (d / "pictures").stat().st_size
        d.rename(OUT)
    close(
        "projection",
        tick,
        bindings=code,
        sources=pin,
        files=files,
        schedule=stats,
        held=len(test),
        image_bytes=nbytes,
        images=len(store.index),
        grid=[min(store.count), max(store.count)],
        width=max(len(x["student"]["ids"]) for x in test),
        sheet=dict(training=detail(train_audit), panel=detail(test_audit)),
        checks=8 * sum(map(len, src["counts"].values())),
        sample_counts=dict(Counter(r["topic"] + "/" + r["lang"] for r in test)),
    )


class Bank(base.Bank):
    def __init__(self, pin, part="training"):
        self.meta = read("projection", pin)
        self.src = read("sources", self.meta["sources"])
        if part not in ("training", "panel"):
            raise ValueError(part)
        path = part + ".jsonl.gz"
        self.rows = list(c.consume(OUT / path, self.meta["files"][path]))
        if [r["row"] for r in self.rows] != list(range(len(self.rows))):
            raise ValueError("Prompt order changed")
        self._get = lru_cache(maxsize=16)(self.load)
        self.fd = None
        if part == "training":
            self.steps = schedule(self.rows)
            if self.meta["schedule"] != summary(self.rows, self.steps):
                raise ValueError("Training schedule changed")
        elif len(self.rows) != self.meta["held"]:
            raise ValueError("Incomplete public projection")

    def __enter__(self):
        self.fd = os.open(
            c.check(OUT / "pictures", self.meta["files"]["pictures"]), os.O_RDONLY
        )
        return self


if __name__ == "__main__":
    project(*sys.argv[1:])
