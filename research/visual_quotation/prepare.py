"""Reprint the teaching entries. Only local geometry and identity form labels."""

from collections import Counter
import sys
import math
import string
from pathlib import Path
import numpy as np

from equisymbol.visual_dialogue import visual_subject as net, volume, ink
from research.visual_evidence_selection.prepare import VOICE
from research.visual_library import choose as background, phrasing
from . import study as s
from .study import c

EACH = 12
N = 4096 * EACH
MAX = net.LIMIT
FILES = ("frames.npy", "cells.npy", "intervals.npy", "trace.jsonl.gz")

# Questions in the previously frozen panels are not imported.
PREFACE = (
    ("", ""),
    ("", ""),
    ("", ""),
    ("", ""),
    ("One question. ", "问一句，"),
    ("For my notes, ", "做笔记时，"),
    ("In your book, ", "根据词典，"),
    ("Reading this page, ", "读到这里，"),
)
AFTER = (
    ("", ""),
    ("", ""),
    ("", ""),
    ("", ""),
    (" Quoting is enough.", " 给出原话就好。"),
    (" I need the exact entry.", " 我要的是词条里的写法。"),
    (" I want to check the wording.", " 我想核对文字。"),
)
BRACKETS = (("", ""), ("", ""), ("", ""), ("“", "”"), ("‘", "’"), ("(", ")"))


def kind(char):
    k = net.LETTERS.find(char)
    if k >= 0:
        return k
    return net.HAN if volume.han(char) else net.OTHER


def transform(a, b, before, after, damage):
    if not damage:
        return a, b
    theta = -math.radians((1 - 2 * (damage % 2)) * (0.35 + 0.14 * (damage % 6)))
    x, y = a - before[0] / 2, b - before[1] / 2
    return (
        after[0] / 2 + math.cos(theta) * x - math.sin(theta) * y,
        after[1] / 2 + math.sin(theta) * x + math.cos(theta) * y,
    )


class TooLong(ValueError):
    pass


def layout(text, folio):
    """Independent coordinates for the optical centres in this edition."""
    if len(text) != len(folio.cells) or any(k in text for k in "\n\r"):
        raise TooLong()
    last = x = 0
    lines = []
    line = []
    for j, (g, char) in enumerate(zip(folio.cells, text, strict=True)):
        if not 24 <= g.height <= 68 or g.width > 928:
            raise TooLong()
        width = min(18, g.width) if char.isspace() else g.width
        if line and x + width > 928:
            n = (
                last
                if last and sum(y[1] for y in line[last:]) < 928 // 3
                else len(line)
            )
            lines.append(line[:n])
            line = line[n:]
            last = 0
            x = sum(y[1] for y in line)
            if x + width > 928:
                lines.append(line)
                x = 0
                line = []
        line.append((j, width, g.height))
        x += width
        if char.isspace():
            last = len(line)
    if line:
        lines.append(line)
    y = 16
    for line in lines:
        h = max([44] + [g[2] for g in line])
        x = 16
        for i, w, v in line:
            if not text[i].isspace():
                yield i, x + w / 2, y + (h - v) // 2 + v / 2
            x += w
        y += h


def painted(text, first, size, serif, damage, *, inspect=False):
    folio = ink.typeset(text, serif)
    view = ink.compose(folio)
    img = ink.snapshot(folio, damage=damage) if damage else view
    x, (fx, fy) = net.field(img)
    if min(fx, fy) < 0.92:
        raise TooLong()
    cells = []
    which = []
    for i, a, b in layout(text, folio):
        if inspect:
            glyph = folio.cells[i]
            u, v = int(a - glyph.width / 2), int(b - glyph.height / 2)
            assert (
                view.crop((u, v, u + glyph.width, v + glyph.height)).tobytes()
                == glyph.original().convert("RGB").tobytes()
            )
        a, b = transform(a, b, view.size, img.size, damage)
        if first <= i < first + size:
            which.append(len(cells))
        cells.append((a * fx, b * fy, kind(text[i])))
    if not 1 <= len(cells) <= MAX:
        raise TooLong()
    assert which == list(range(which[0], which[0] + size))
    y = np.asarray(cells, dtype="<f4")
    grid = np.floor(y[:, :2] / np.array([net.SIZE_X, net.SIZE_Y])).astype(np.int32)
    if len(np.unique(grid, axis=0)) != len(y):
        raise TooLong()
    return x, y, (which[0], which[-1], len(y)), ink.visual_hash(img)


def choice(rng, seq):
    return seq[int(rng.integers(len(seq)))]


def stimulus(book, r, position, i, rng):
    lang = (position + i) % 2
    novel = r["pool"] == "word" and position in (4, 9)
    head = r["title"]
    if novel:
        while True:
            head = "".join(
                choice(rng, string.ascii_letters)
                for _ in range(int(rng.integers(9, 20)))
            )
            if book.lookup(head) is None:
                break
    for _ in range(80):
        controls = list(r["targets"]) + ([r["extra"]] if r["extra"] else [])
        field = choice(rng, controls if position % 2 == 0 else sorted(phrasing.NAMES))
        name = phrasing.NAMES[field][lang]
        pre, post = choice(rng, BRACKETS)
        a, b = choice(rng, VOICE)[lang].format(w="\x01", f=name).split("\x01")
        if a.endswith(("“", "‘")):
            pre = post = ""
        left = choice(rng, PREFACE)[lang] + a + pre
        right = post + b + choice(rng, AFTER)[lang]
        text = left + head + right
        serif = bool(rng.integers(2))
        if not ink.supported(text, serif):
            continue
        damage = int(rng.integers(1, 32)) if rng.random() < 0.56 else 0
        try:
            x, y, z, d = painted(
                text,
                len(left),
                len(head),
                serif,
                damage,
                inspect=(i * EACH + position) % 128 == 0,
            )
        except TooLong:
            continue
        return (
            x,
            y,
            z,
            dict(
                rank=r["rank"],
                pool=r["pool"],
                position=position,
                lang=lang,
                word=head,
                page=d,
                serif=serif,
                damage=damage,
                novel=novel,
                text=text,
            ),
        )
    raise ValueError("Cannot render a teaching request")


def read_material(saved):
    for name in FILES:
        c.check(s.W / name, saved["files"][name])
    arrays = [np.load(s.W / f, allow_pickle=False, mmap_mode="c") for f in FILES[:3]]
    if [a.shape for a in arrays] != [(N, net.HEIGHT, net.WIDTH), (N, MAX, 3), (N, 3)]:
        raise ValueError("Incomplete geometry")
    return arrays


def main(method):
    t = s.start("prepare")
    if method != s.METHOD:
        raise ValueError(method)
    b = s.bind(
        s.R / "prepare.py",
        background.R / "choose.py",
        background.R / "phrasing.py",
        c.M / "volume.py",
        Path("research/visual_evidence_selection/prepare.py"),
    )
    train = background.source(s.TRAIN, "fit")
    assert len(train) == 4096
    rng = np.random.default_rng(s.SEED)
    frames = np.zeros((N, net.HEIGHT, net.WIDTH), np.uint8)
    cells = np.zeros((N, MAX, 3), "<f4")
    spans = np.zeros((N, 3), "<i2")
    events = []
    totals = Counter()
    with volume.library() as book:
        for i, r in enumerate(train):
            for p in range(EACH):
                n = i * EACH + p
                x, y, z, item = stimulus(book, r, p, i, rng)
                frames[n] = x
                cells[n, : len(y)] = y
                spans[n] = z
                totals[r["pool"]] += 1
                totals["damaged"] += int(item["damage"] > 0)
                totals["serif"] += int(item["serif"])
                totals["novel"] += int(item["novel"])
                events.append(item)
            if (i + 1) % 256 == 0:
                print("pages", i + 1, round(c.cost(t)["wall_s"], 1), flush=True)
    assert totals["novel"] == 4096
    hashes = {}
    for name, array in zip(FILES[:3], (frames, cells, spans), strict=True):
        hashes[name] = c.install(
            s.W / name, lambda f: np.save(f, array, allow_pickle=False)
        )
    hashes[FILES[3]] = c.rows(s.W / FILES[3], events)
    check = read_material(dict(files=hashes))
    assert np.array_equal(spans, check[-1])
    s.end(
        "prepare",
        t,
        b,
        training=s.TRAIN,
        method=method,
        seed=s.SEED,
        pages=len(train),
        examples=N,
        visible=int(spans[:, 2].sum()),
        largest=int(spans[:, 2].max()),
        classes=dict(totals),
        bytes=sum(x.nbytes for x in check),
        files=hashes,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
