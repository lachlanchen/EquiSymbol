"""Project anonymous mixed streams, preserving the exact public reading path."""

from collections import Counter
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo
import os
import sys
import zlib
import numpy as np
import torch

from equisymbol.visual_dialogue import mixed as mix, prompt, reading
from radial.ilm.tokens import lexicon
from radial.stream_actions import Alphabet
from research.visual_dialogue import blocks, prepare, learn
from . import sources as s, messages as m
from .download import E, R, c, SEED

CACHE = prepare.CACHE.parent / "linked-pages"
ROOT = CACHE / "inputs"
FILES = ("surfaces", "turns.jsonl.gz", "held.jsonl.gz", "written.zip")
CODE = [
    R / "project.py",
    c.R / "prepare.py",
    c.R / "learn.py",
    c.M / "mixed.py",
    c.M / "reading.py",
    c.R / "blocks.py",
    "equisymbol/visible_reply.py",
    "radial/stream_exchange.py",
    "radial/stream_folio.py",
]
LIMIT = 128


def open_cells(z, h):
    payload = z.read(h + ".eqg")
    assert c.digest(payload) == h
    return reading.restore({"glyphs.eqg": payload})


def question(streams):
    return mix.splice(*streams)


def schedule(rows):
    turns = []
    if not rows or len(rows) % 16:
        raise ValueError("Exactly sixteen presentations per update")
    for j in range(0, len(rows), 4):
        group = rows[j : j + 4]
        shapes = learn.size(group)
        if shapes.width > 2048 or shapes.scores > 768:
            raise ValueError("The complete quartet exceeds its training budget")
        assert [(r["exchange"], r["reverse"]) for r in group] == list(m.DIRECTIONS)
        assert [r["row"] for r in group] == list(range(j, j + 4))
        assert all(r["group"] == j // 4 for r in group)
        a, b, d, e = (r["y"] for r in group)
        if not a == e or not b == d or a == b:
            raise ValueError("Expected distinct AB and BA completions")
        if [r["teacher"]["planes"][0]["rgb"] for r in group] != [
            r["student"]["planes"][r["reverse"]]["rgb"] for r in group
        ]:
            raise ValueError("Teacher saw the wrong page")
        turns.append(list(range(j, j + 4)))
    rng = np.random.Generator(np.random.PCG64(SEED))
    order = [turns[i] for i in rng.permutation(len(turns))]
    return [order[j : j + 4] for j in range(0, len(order), 4)]


class Projector:
    def __init__(self, proc, cards, words, out):
        self.proc = proc
        self.cards = cards
        self.words = words
        self.out = out
        self.parts = {}
        self.bank = {}
        self.shape = Counter()
        self.photo = lru_cache(maxsize=6)(self.load)

    def load(self, addr):
        stream = open_cells(self.cards, addr)
        assert len(stream.glyphs) == 1
        return stream

    def wording(self, text):
        if text not in self.parts:
            q = mix.splice(text)
            raw = q.assets()["glyphs.eqg"]
            h = c.digest(raw)
            self.words.writestr(ZipInfo(h + ".eqg"), raw)
            stream = open_cells(self.words, h)
            assert stream == q and mix.runs(stream) == (text,)
            self.parts[text] = (stream, h)
        return self.parts[text]

    def plane(self, addr, rgb, plane):
        # Recompute all prompts through the public path. Reuse only images that
        # match in both physical address and every resulting tensor byte.
        key = (addr, plane.grid)
        u = prepare.pack(plane.values)
        raw = u.numpy().tobytes()
        signature = c.digest(raw)
        if key not in self.bank:
            data = zlib.compress(raw, 1)
            offset = self.out.tell()
            self.out.write(data)
            check = os.pread(self.out.fileno(), len(data), offset)
            if zlib.decompress(check) != raw:
                raise ValueError("Image round trip failed")
            self.bank[key] = dict(
                grid=plane.grid,
                rgb=rgb,
                sha256=signature,
                n=plane.length,
                size=len(data),
                offset=offset,
            )
            self.shape[plane.length] += 1
        rec = self.bank[key]
        if rec["sha256"] != signature or rec["rgb"] != rgb:
            raise ValueError("Inconsistent physical image projection")
        return rec

    def ask(self, pages, text, *, isolated=False):
        chunks = []
        ids = []
        for i, p in enumerate(pages):
            if i:
                item, h = self.wording("\n")
                chunks.append(item)
                ids.append(h)
            chunk = self.photo(p["card"])
            assert chunk.glyphs.cells[0].digest == p["glyph"]
            chunks.append(chunk)
            ids.append(p["card"])
        directive, digest = self.wording("\n" + text)
        chunks.append(directive)
        ids.append(digest)
        strip = question(chunks)
        if isolated:
            # Use the paired crop resolution. Only the meter of the grid
            # differs from the single-photo control.
            assert len(pages) == 1
            cell = strip.glyphs.cells[0]
            img = mix.rectangle(cell)
            plane = prompt.Plane.prepare(self.proc, img, mix.BUDGET // 2)
            prefix, (opening, closing), suffix = mix.surround(self.proc.tokenizer)
            tokens = (
                prefix
                + (opening,)
                + (prompt.IMAGE_ID,) * plane.length
                + (closing,)
                + mix.codes(self.proc.tokenizer, "\n" + text)
                + suffix
            )
            result = prompt.Prompt(tokens, (plane,))
        else:
            plan = mix.plan(self.proc, strip)
            if plan.route != "inline":
                raise ValueError(
                    ("Expected interleaved reading", plan.route, plan.fallback)
                )
            result = plan.target
        projected = [
            self.plane(q["card"], q["image"], z)
            for q, z in zip(pages, result.planes, strict=True)
        ]
        return dict(
            ids=result.ids,
            planes=projected,
            chunks=ids,
            ink=strip.glyphs.fingerprint,
            cells=len(strip.glyphs),
        )


def fit_examples(rows, proj, alphabet):
    for i, r in enumerate(rows):
        task, lang = r["task"], r["language"]
        teachers = [
            proj.ask([item], m.separate(task, lang), isolated=True)
            for item in r["pages"]
        ]
        for j, (x, v) in enumerate(m.DIRECTIONS):
            prompt_text = m.direction(task, lang, v, r["style"])
            student = proj.ask(m.ordered(r["pages"], x, 0), prompt_text)
            y = prepare.target(
                alphabet, "\n".join(p["answer"] for p in m.ordered(r["pages"], x, v))
            )
            yield dict(
                row=i * 4 + j,
                group=i,
                task=task,
                student=student,
                teacher=teachers[x ^ v],
                y=y,
                exchange=x,
                reverse=v,
                language=lang,
            )


def presentations(held):
    for i, r in enumerate(held):
        if i != r["index"]:
            raise ValueError("Question order changed")
        pair = r["section"] == "pair"
        assert len(r["pages"]) == (2 if pair else 1)
        for x, v in m.DIRECTIONS if pair else [(0, 0)]:
            yield dict(
                index=i,
                id=f"{i}/{x}{v}",
                exchange=x,
                reverse=v,
                task=r["task"],
                language=r["language"],
                section=r["section"],
            )


def held_examples(rows, proj):
    for item in presentations(rows):
        r = rows[item["index"]]
        lang = r["language"]
        if r["section"] == "pair":
            prompt_text = m.direction(r["task"], lang, item["reverse"])
            pages = m.ordered(r["pages"], item["exchange"], 0)
        else:
            prompt_text = m.SINGLE[("en", "zh").index(lang)]
            pages = r["pages"]
        view = proj.ask(pages, prompt_text)
        yield dict(**item, message=view, n=len(view["ids"]))


def reserve(part, records, tick):
    data = []
    for r in records:
        data.append(r)
        if len(data) % 256 == 0 or len(data) in (1, 16):
            print(
                "project", part, len(data), round(c.cost(tick)["wall_s"], 2), flush=True
            )
    return data


def run(pin):
    tick = c.start()
    target = E / "projection.json"
    if ROOT.exists() or target.exists():
        raise FileExistsError(ROOT)
    torch.set_num_threads(1)
    data = s.read(pin)
    materials = c.read(prepare.release.ASSETS, prepare.release.PIN)
    bindings = {
        **data["bindings"],
        str(s.OUT): pin,
        **c.pins(CODE + list(prepare.CODE)),
        str(prepare.release.ASSETS): prepare.release.PIN,
    }
    for f in materials["base"]["files"]:
        if f["file"] != "model.safetensors":
            bindings[str(prepare.release.ROOT / f["file"])] = f["sha256"]
    c.verify(bindings)
    arms, path = s.inputs(pin, "fit")
    held, _ = s.inputs(pin, "held")
    assert [s.public(x) for x in held] == data["roster"]
    proc = prepare.processor()
    prepare.address(proc)
    alphabet = Alphabet.qwen(lexicon().alphabet.spelling)
    CACHE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=CACHE) as tmp:
        tmp = Path(tmp) / "inputs"
        tmp.mkdir()
        with ZipFile(path) as cards, ZipFile(tmp / FILES[3], "x") as words, (
            tmp / FILES[0]
        ).open("x+b", buffering=0) as out:
            projector = Projector(proc, cards, words, out)
            turns = reserve("training", fit_examples(arms, projector, alphabet), tick)
            plan = schedule(turns)
            panel = reserve("held", held_examples(held, projector), tick)
            counts = dict(
                images=len(projector.bank),
                grid=projector.shape,
                bytes=out.tell(),
                prompts=len(projector.parts),
                held=len(panel),
                held_positions=sum(x["n"] for x in panel),
                pictures=sum(len(x["message"]["planes"]) for x in panel),
            )
            projector.photo.cache_clear()
        c.rows(tmp / FILES[1], turns)
        c.rows(tmp / FILES[2], panel)
        files = {f: c.sha(tmp / f) for f in FILES}
        order = learn.summary(turns, plan)
        assert (
            len(plan) == 512
            and len(turns) == 8192
            and counts["held"]
            == sum(1 if r["section"] == "single" else 4 for r in data["roster"])
        )
        c.verify(bindings)
        tmp.rename(ROOT)
    result = dict(
        bindings=bindings,
        sources=pin,
        counts=counts,
        files=files,
        order=order,
        order_id=blocks.manifest(0, plan),
        cap=LIMIT,
        cost=c.cost(tick),
    )
    print(
        c.save(target, result),
        counts["bytes"],
        order["padded_positions"],
        result["cost"],
        flush=True,
    )


def meta(pin):
    data = c.read(E / "projection.json", pin)
    c.verify(data["bindings"])
    return data


class Cache(prepare.Planes):
    def __init__(self, pin, *, training=True):
        self.meta = meta(pin)
        k = 1 if training else 2
        self.turns = list(c.consume(ROOT / FILES[k], self.meta["files"][FILES[k]]))
        if training:
            self.schedule = schedule(self.turns)
            assert self.meta["order_id"] == blocks.manifest(0, self.schedule)
        else:
            assert len(self.turns) == self.meta["counts"]["held"]
        self.path = c.check(ROOT / FILES[0], self.meta["files"][FILES[0]])
        self.fd = os.open(self.path, os.O_RDONLY)
        self._load = lru_cache(maxsize=12)(self._uncached)


if __name__ == "__main__":
    run(*sys.argv[1:])
