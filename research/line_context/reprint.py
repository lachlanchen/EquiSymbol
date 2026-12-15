"""A paired intervention on book typography. Every source site keeps its original label."""

from collections import Counter
from functools import lru_cache
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter
import os
import sys
import unicodedata as ud

from fontTools.ttLib import TTFont
import numpy as np
from PIL import ImageFont

from research.line_eye import material as m, train, sources
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt


PUBLIC = sources.PUBLIC / "context"
LOCAL = sources.LOCAL / "context"
NOTE = PUBLIC / "print.json"
PAIR = LOCAL / "press"
RECIPE = PUBLIC / "protocol.md"
PLAN = "d84aad6e2a39f4f53b051e79169dd1df4d7b16c4f44c59c76e02ae0691960c15"
SEED = 8125244
SIZE = (18, 21, 23, 25, 28, 32, 35)
ROOT = Path("/usr/share/fonts")
FONTS = {
    "ming": (ROOT / "truetype/arphic/uming.ttc", 0),
    "kai": (ROOT / "truetype/arphic/ukai.ttc", 0),
    "mono": (ROOT / "truetype/dejavu/DejaVuSansMono.ttf", 0),
    "courier": (ROOT / "truetype/liberation/LiberationMono-Regular.ttf", 0),
    "fixed": (ROOT / "truetype/noto/NotoSansMono-Regular.ttf", 0),
    "latin": (ROOT / "truetype/noto/NotoSans-Regular.ttf", 0),
    "roman": (ROOT / "truetype/noto/NotoSerif-Regular.ttf", 0),
    "italic": (ROOT / "truetype/dejavu/DejaVuSerif-Italic.ttf", 0),
    "regular": (ROOT / "opentype/noto/NotoSansCJK-Regular.ttc", 2),
    "book": (ROOT / "opentype/noto/NotoSerifCJK-Regular.ttc", 2),
    "light": (ROOT / "opentype/noto/NotoSansCJK-Light.ttc", 2),
    "heavy": (ROOT / "opentype/noto/NotoSansCJK-Bold.ttc", 2),
    "rare": (ROOT / "truetype/hanazono/HanaMinB.ttf", 0),
    "extra": (ROOT / "truetype/hanazono/HanaMinA.ttf", 0),
}
FALLBACK = ("regular", "book", "latin", "extra", "rare")
# A single CJK title embedded in Latin prose does not force a CJK display face.
LATIN = (
    ("ming",) * 5
    + ("kai",) * 2
    + ("mono", "fixed", "courier") * 2
    + ("latin", "roman", "italic", "regular", "book")
)
CJK = ("ming",) * 4 + ("kai", "regular", "light", "book", "heavy") * 2


def bindings():
    if not __debug__ or sha(RECIPE) != PLAN or sha(m.MATERIAL) != train.TRAIN:
        raise ValueError("Authenticate original press and new protocol")
    return dict(
        plan=PLAN,
        seed=SEED,
        sizes=list(SIZE),
        original=train.TRAIN,
        labels=read(m.MATERIAL)["files"]["labels.u16"],
        bindings={
            p: sha(p)
            for p in (
                "research/line_context/reprint.py",
                "research/line_eye/material.py",
                "radial/ilm/line_geometry.py",
            )
        },
        fonts={name: dict(file=p.name, index=i, sha=sha(p)) for name, (p, i) in FONTS.items()},
    )


@lru_cache(None)
def cmap(name):
    path, index = FONTS[name]
    with TTFont(path, fontNumber=index, lazy=True) as f:
        return frozenset(c for c, v in f.getBestCmap().items() if f.getGlyphID(v))


@lru_cache(None)
def face(name, pt):
    p, i = FONTS[name]
    return ImageFont.truetype(str(p), pt, index=i, layout_engine=ImageFont.Layout.BASIC)


@lru_cache(130000)
def paint(name, size, c):
    if ord(c) not in cmap(name) or not c.isprintable() or ud.category(c).startswith("M"):
        return None
    font = face(name, size)
    advance = int(round(font.getlength(c)))
    if advance < 1:
        return None
    if c == " ":
        return (advance, 0, 0, None)
    mask, (x, y) = font.getmask2(c, mode="L", anchor="ls")
    if not mask.getbbox():
        return None
    return advance, x, y, np.frombuffer(bytes(mask), np.uint8).reshape(mask.size[::-1])


def stamp(labels, chars, name, size, extra):
    line = []
    replaced = 0
    for k, c in zip(labels, chars, strict=True):
        for f in (name, *FALLBACK):
            v = paint(f, size, c)
            if v is not None:
                replaced += int(f != name)
                break
        else:
            return None, "absent", 0
        width, x, y, a = v
        line.append((k, (max(2, width + extra), x, y, a)))
    a, why = m.stamp_line(line, size)
    return a, why, replaced


def paired(path):
    m.verify(train.TRAIN)
    names = m.support()
    stats = Counter()
    selected = Counter()
    draws = Counter()
    sizes = Counter()
    spaces = Counter()
    labels = np.memmap(m.STORE / "labels.u16", mode="r", dtype=np.uint16, shape=(train.N, m.CAP))
    positions = 0
    shape = m.WIDTH * m.HEIGHT
    loc = 2 * m.CAP * 4
    with (path / "lines.u8").open("xb") as imgs, (path / "centers.f32").open("xb") as sites, (
        m.STORE / "lines.u8"
    ).open("rb") as old, (m.STORE / "centers.f32").open("rb") as prior:
        for i, row in enumerate(labels):
            if i % 16384 == 0:
                print("paired", i, stats["fallback_line"], flush=True)
            rng = Random(SEED + 17 * i)
            n = int(np.count_nonzero(row))
            assert 4 <= n <= m.CAP and row[:n].min() > 0 and not row[n:].any()
            ids = (row[:n] - 1).tolist()
            chars = [names[j] for j in ids]
            family = CJK if sum(ord(c) >= 0x2E80 for c in chars) > n / 4 else LATIN
            positions += n
            for trial in range(4):
                font = rng.choice(family)
                pt = rng.choice(SIZE)
                extra = rng.choice((0, 0, 0, 0, 1, 1, 2))
                draws[font] += 1
                rec, cause, moved = stamp(ids, chars, font, pt, extra)
                stats[cause] += 1
                if rec is not None:
                    ink, target, xy = rec
                    assert target == row.tobytes()
                    stats["fallback_sites"] += moved
                    stats["alternate_sites"] += n
                    selected[font] += 1
                    sizes[str(pt)] += 1
                    spaces[str(extra)] += 1
                    break
            else:
                stats["fallback_line"] += 1
                old.seek(i * shape)
                prior.seek(i * loc)
                ink, xy = old.read(shape), prior.read(loc)
            assert len(ink) == shape and len(xy) == loc
            imgs.write(ink)
            sites.write(xy)
    assert positions == train.LENGTH and sum(selected.values()) + stats["fallback_line"] == train.N
    return dict(
        rows=train.N,
        positions=positions,
        stats=stats,
        selected=selected,
        attempts=draws,
        letter_spacing=spaces,
        sizes=sizes,
        files={name: sha(path / name) for name in ("lines.u8", "centers.f32")},
    )


def verify(pin):
    if not pin or sha(NOTE) != pin:
        raise ValueError("Pin the paired training material")
    info = read(NOTE)
    if info["inputs"] != bindings() or any(sha(PAIR / k) != v for k, v in info["files"].items()):
        raise ValueError("Earlier paired material changed")
    if sha(m.STORE / "labels.u16") != info["inputs"]["labels"]:
        raise ValueError("Labels changed")
    return info


def prepare(plan):
    t = perf_counter()
    root = cpu()
    if plan != PLAN or NOTE.exists() or PAIR.exists():
        raise ValueError("One new rendering with the sealed plan")
    pins = bindings()
    LOCAL.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=LOCAL) as folder:
        path = Path(folder) / "press"
        path.mkdir()
        counts = paired(path)
        assert bindings() == pins
        os.rename(path, PAIR)
    cost = receipt(root, t)
    assert not cost["swap_bytes"] and cost["seconds"] <= 2700
    write(NOTE, dict(inputs=pins, **counts, cost=cost))
    print(sha(NOTE), dict(counts["stats"]), cost, flush=True)


if __name__ == "__main__":
    prepare(*sys.argv[1:])
