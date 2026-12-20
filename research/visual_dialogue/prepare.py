"""Lossless input tensor cache. The evaluation path does not open references."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
import sys
import os
from functools import lru_cache
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import zlib

import numpy as np
import torch

from radial.stream_actions import Alphabet
from radial.ilm.tokens import lexicon
from radial import stream_visual_slots as release
from equisymbol.visual_dialogue import ink, prompt
from research.printed_questions.prepare import processor
from . import common as c
from . import corpus

CACHE = Path.home() / ".cache/equisymbol/visual-dialogue"
CODE = (
    c.R / "prepare.py",
    c.M / "prompt.py",
    "equisymbol/visual_trace.py",
    "radial/stream_visual_slots.py",
    "radial/stream_actions.py",
    "research/printed_questions/prepare.py",
)
KEYS = ("fit", "panel")
FILES = ("surfaces", "turns.jsonl.gz")


def target(alphabet, text):
    ids = alphabet.encode(text)
    if not ids or len(ids) > 512:
        raise ValueError("Unusable answer")
    return ids + (prompt.END,)


def files(part):
    if part not in KEYS:
        raise ValueError("Unknown split")
    return CACHE / ("inputs-" + part)


def pack(x):
    if x.dtype != torch.float32 or x.device.type != "cpu":
        raise TypeError("Expected CPU image tensor")
    u = x.add(1).mul_(127.5).round_().byte()
    if not torch.equal(unpack(u), x):
        raise ArithmeticError(
            "Display quantization changed the visual processor output"
        )
    return u


def unpack(u):
    return u.float().sub_(127.5).div_(127.5)


def address(proc):
    a = proc.image_processor
    if not (
        a.image_mean == [0.5] * 3
        and a.image_std == [0.5] * 3
        and a.patch_size == 16
        and a.temporal_patch_size == 2
        and a.merge_size == 2
        and proc.image_token_id == prompt.IMAGE_ID
    ):
        raise ValueError("Wrong image processor")


def bind(part, pin):
    paths = {**c.common(), **c.pins(CODE)}
    paths[str(c.E / ("training.json" if part == "fit" else "panel.json"))] = pin
    paths[str(release.ASSETS)] = release.PIN
    data = c.read(release.ASSETS, release.PIN)
    for x in data["base"]["files"]:
        if x["file"] != "model.safetensors":
            paths[str(release.ROOT / x["file"])] = x["sha256"]
    c.verify(paths)
    return paths


class Store:
    """Use a single copy of each quantized tensor across equal questions or views."""

    def __init__(self, proc, fp):
        self.proc = proc
        self.fp = fp
        self.catalog = {}
        self.shapes = Counter()
        self.raw = 0

    def plane(self, image, limit):
        fingerprint = ink.visual_hash(image)
        k = (limit, fingerprint)
        if k not in self.catalog:
            x = prompt.Plane.prepare(self.proc, image, limit)
            u = pack(x.values)
            payload = zlib.compress(u.numpy().tobytes(), 1)
            s = dict(
                offset=self.fp.tell(),
                size=len(payload),
                grid=x.grid,
                n=x.length,
                rgb=fingerprint,
            )
            self.catalog[k] = s
            self.shapes[x.length] += 1
            self.raw += u.numel()
            self.fp.write(payload)
        return self.catalog[k]

    def turn(self, parts, planes):
        return dict(
            ids=prompt.script(self.proc.tokenizer, parts, [p["n"] for p in planes]),
            planes=planes,
        )


def training(data, bank, alphabet):
    for i, r in enumerate(data):
        q = r["question"]
        printed = r.get("page")
        actual = r.get("file")
        pics = []
        if actual:
            x = c.check(actual, r["photo"]).read_bytes()
            page = ink.snapshot(x)
        elif printed:
            page = ink.snapshot(
                prompt.drawable(printed), serif=r["serif"], damage=r["damage"]
            )
        else:
            page = None
            assert r["task"] == "dialogue"
        if page:
            pics.append(bank.plane(page, prompt.PAGE))
        # No teacher-request ever contains a reference turn. When the source
        # is a real photograph it is the same object in both views.
        if actual:
            teacher = bank.turn(prompt.roles(q, True, False), list(pics))
        else:
            teacher = bank.turn([prompt.direct(q, printed)], [])
        if r["picture"]:
            ask = ink.snapshot(
                prompt.drawable(q), serif=not r["serif"], damage=r["damage"]
            )
            pics.append(bank.plane(ask, prompt.ASK))
        student = bank.turn(prompt.roles(q, page is not None, r["picture"]), pics)
        if student["ids"] == teacher["ids"] and student["planes"] == teacher["planes"]:
            raise ValueError("Expected a distinct witness view")
        y = target(alphabet, r["answer"])
        yield dict(
            row=i, pair=i // 2, task=r["task"], student=student, teacher=teacher, y=y
        )


def evaluation(records, bank, path):
    with ZipFile(path) as z:

        def get(key, limit):
            if (limit, key) in bank.catalog:
                return bank.catalog[limit, key]
            b = z.read(key + ".png")
            im = ink.photo(b)
            if ink.visual_hash(im) != key:
                raise ValueError("Corrupt source RGB")
            return bank.plane(im, limit)

        for i, r in enumerate(records):
            page = get(r["page_rgb"], prompt.PAGE)
            replacement = get(r["replacement"], prompt.PAGE)
            question = get(r["question_rgb"], prompt.ASK)
            variants = {}
            for v in c.VIEWS:
                if v == "typed" and r["task"] not in ("reading", "wmt22"):
                    continue
                pics = [replacement if v == "replacement" else page]
                if v != "typed":
                    pics.append(question)
                variants[v] = bank.turn(
                    prompt.roles(r["question"], True, v != "typed"), pics
                )
            yield dict(row=i, id=r["id"], task=r["task"], variants=variants)


def bounds(seq):
    x = np.asarray(seq, dtype=np.int64)
    return dict(
        n=len(x),
        total=int(x.sum()),
        maximum=int(x.max()),
        minimum=int(x.min()),
        median=float(np.median(x)),
    )


def collect(items):
    counts = Counter()
    for r in items:
        t = r["task"]
        if "variants" in r:
            for v, tap in r["variants"].items():
                counts[t + "/" + v] += 1
        else:
            counts[t] += 1
    if "variants" in items[0]:
        return dict(
            counts=counts,
            requests=bounds(
                [len(v["ids"]) for q in items for v in q["variants"].values()]
            ),
        )
    return dict(
        counts=counts,
        student=bounds([len(q["student"]["ids"]) for q in items]),
        teacher=bounds([len(q["teacher"]["ids"]) for q in items]),
        answers=bounds([len(q["y"]) for q in items]),
        total_training=bounds(
            [len(q["student"]["ids"]) + len(q["y"]) - 1 for q in items]
        ),
    )


def project(part, pin, out, limit=None):
    proc = processor()
    address(proc)
    with (out / "surfaces").open("xb") as f:
        bank = Store(proc, f)
        if part == "fit":
            data = corpus.training(pin)
            if limit:
                data = data[:limit]
            inputs = training(data, bank, Alphabet.qwen(lexicon().alphabet.spelling))
        elif part == "panel":
            data = c.roster(pin)
            if limit:
                data = data[:limit]
            inputs = evaluation(data, bank, c.frames(pin))
        else:
            raise ValueError("Unknown input cache")
        collected = []
        t = c.timeline()
        for i, row in enumerate(inputs):
            collected.append(row)
            if i == 31 or i % 512 == 511:
                print(
                    "view",
                    part,
                    i + 1,
                    f.tell(),
                    round(c.cost(t)["wall_s"], 1),
                    flush=True,
                )
        size = f.tell()
    result = collect(collected)
    result.update(
        distinct=len(bank.catalog), bytes=size, raw=bank.raw, max_plane=max(bank.shapes)
    )
    c.rows(out / "turns.jsonl.gz", collected)
    result["files"] = {name: c.sha(out / name) for name in FILES}
    return result


def prepare(part, pin):
    t = c.start()
    location = files(part)
    record = c.E / ("planes-" + part + ".json")
    if record.exists() or location.exists():
        raise FileExistsError(location)
    binding = bind(part, pin)
    CACHE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=CACHE) as stage:
        out = Path(stage) / part
        out.mkdir()
        result = project(part, pin, out)
        assert bind(part, pin) == binding
        result.update(part=part, bindings=binding, receipt=pin, cost=c.cost(t))
        out.rename(location)
        print(c.save(record, result), result["cost"], flush=True)


class Planes:
    def __init__(self, part, pin):
        self.meta = c.closed("planes-" + part + ".json", pin)
        assert self.meta["part"] == part and self.meta["bindings"] == bind(
            part, self.meta["receipt"]
        )
        folder = files(part)
        self.turns = list(
            c.consume(folder / "turns.jsonl.gz", self.meta["files"]["turns.jsonl.gz"])
        )
        self.path = c.check(folder / "surfaces", self.meta["files"]["surfaces"])
        assert collect(self.turns) == {k: self.meta[k] for k in collect(self.turns)}
        self.fd = os.open(self.path, os.O_RDONLY)
        self._load = lru_cache(maxsize=16)(self._uncached)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._load.cache_clear()
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def _uncached(self, offset, nbytes):
        data = zlib.decompress(os.pread(self.fd, nbytes, offset))
        return unpack(
            torch.frombuffer(bytearray(data), dtype=torch.uint8).view(-1, 1536)
        )

    def prompt(self, record):
        planes = []
        for p in record["planes"]:
            v = self._load(p["offset"], p["size"])
            f = prompt.Plane(v, tuple(p["grid"]))
            if v.shape != (4 * f.length, 1536) or f.length != p["n"]:
                raise ArithmeticError("Unexpected grid in the cache")
            planes.append(f)
        return prompt.Prompt(tuple(record["ids"]), tuple(planes))


if __name__ == "__main__":
    prepare(*sys.argv[1:])
