"""Compile training faces on the original two axes. Record where a face substitutes a drawing."""

from collections import Counter
from pathlib import Path
import sys

from fontTools.ttLib import TTFont
import numpy as np
from PIL import ImageFont

from research.writing_hands import ink as old, study as prior
from . import study as s
from .study import c

m, grid = old.m, old.grid
SIDE = old.SIDE
N = grid.SIZE
PEDIGREE = (
    (
        "opentype/noto/NotoSansCJK-Light.ttc",
        2,
        "872def437cf8b9c41bf1736da891e34a8c25b764c0c4a51418d3745570660f42",
    ),
    (
        "opentype/noto/NotoSansCJK-Black.ttc",
        2,
        "3cffb10242b4b7e6edd439ebf3bd7e392345525e093ea08149e0a0158a1b5151",
    ),
    (
        "opentype/noto/NotoSerifCJK-Light.ttc",
        2,
        "bba932b49cca42f41eb90ed699ec03832767cc1b743781ca070e2ac81263b0fb",
    ),
    (
        "opentype/noto/NotoSerifCJK-Black.ttc",
        2,
        "f9ea56d72ca0f7fb6cbb550eb40b1002686f10fb9173bbca80210caa12e7b861",
    ),
    (
        "truetype/arphic-gbsn00lp/gbsn00lp.ttf",
        0,
        "705ec2dba81eaee1208e4ed5d3ff23ab259292e8e0e163ea3de297ef1317007a",
    ),
    (
        str(c.HOME / "materials/calligraphic/lxgw/LXGWWenKai-Regular.ttf"),
        0,
        "2d73eea94ad808999d90c0000c239a84a33b09d4bc6ab6c5b8bbf1eda8a7fc8b",
    ),
)
FACES = len(PEDIGREE)
TILES = "pen.u8"
CHOSEN = "lines.u8"
ORIGIN = "origins.u8"


def located():
    for name, slot, pin in PEDIGREE:
        p = Path(name) if name.startswith(".local") else Path("/usr/share/fonts") / name
        yield c.check(p, pin), slot


def arrange(height, width, x, y):
    """Paste in the common baseline coordinate system, including overhang."""
    source = (
        slice(max(-y, 0), min(height, SIDE - y)),
        slice(max(-x, 0), min(width, SIDE - x)),
    )
    dest = (
        slice(max(y, 0), min(y + height, SIDE)),
        slice(max(x, 0), min(x + width, SIDE)),
    )
    if any(q.start >= q.stop for q in (*dest, *source)):
        return None
    return source, dest


def tile(font, ch):
    plane = np.zeros((SIDE, SIDE), dtype="u1")
    mask, (left, top) = font.getmask2(ch, mode="L", anchor="ls")
    w, h = mask.size
    origin = arrange(h, w, left + round((SIDE - font.getlength(ch)) / 2), top + 23)
    if origin is not None:
        source, dest = origin
        ink = np.array(mask, dtype="u1").reshape(h, w)
        plane[dest] = ink[source]
    return plane if plane.any() else None


def paint(names, basic):
    layers = []
    kinds = []
    for path, index in located():
        with TTFont(path, fontNumber=index) as ft:
            supported = {k for k, v in ft.getBestCmap().items() if v != ".notdef"}
        font = ImageFont.truetype(
            str(path), 26, index=index, layout_engine=ImageFont.Layout.BASIC
        )
        layer = basic.copy()
        kind = np.zeros(len(names), "u1")
        for j, ch in enumerate(names):
            if ch is None or ch.isspace():
                continue
            if ord(ch) in supported:
                plane = tile(font, ch)
                if plane is not None:
                    layer[j] = plane
                    kind[j] = 1
                    continue
            kind[j] = 2
        assert np.array_equal(layer[kind != 1], basic[kind != 1])
        layers.append(layer)
        kinds.append(kind)
    return np.stack(layers), np.stack(kinds)


def files():
    return [
        s.R / "pens.py",
        s.R / "learn.py",
        "tests/test_ink_pressure.py",
        prior.R / "learn.py",
        c.check(prior.path("hands"), s.STOCK),
        c.check(prior.path("ink"), s.DRAWINGS_INK),
        prior.R / "ink.py",
        prior.R / "study.py",
        *(path for path, _ in located()),
        *m.files(),
    ]


def tally(order, code, layers, record):
    # Retain the original drawing provenance, even for punctuators and open cases.
    draws = prior.read("ink", s.DRAWINGS_INK)
    addresses = np.load(prior.file(draws, old.TRACE), allow_pickle=False)
    table = np.fromfile(prior.file(draws, old.TRAIN), "<i4").reshape(
        prior.EPOCHS, m.N, -1
    )
    assert addresses.shape == (draws["forms"] - N, 5) and table.shape[-1] == m.LENGTH
    kind = np.r_[np.zeros(N, np.int32), addresses[:, 3]]
    letter = np.r_[np.arange(N), addresses[:, 1]]
    usage = Counter()
    parts = Counter()
    per = np.zeros((FACES, 3), np.int64)
    rng = np.random.default_rng(s.SEED)
    choices = rng.integers(FACES, size=(len(order), 24), dtype="u1")
    for j, chunk in enumerate(np.split(order, prior.EPOCHS)):
        lines = chunk[:, 48:] - m.N
        for i, key in ((0, "unchanged"), (12, "new_pressure")):
            rows = lines[:, i : i + 12]
            surfaces = table[j, rows]
            np.testing.assert_array_equal(letter[surfaces], code[rows])
            cnt = np.bincount(kind[surfaces].ravel(), minlength=len(old.CATEGORIES))
            for name, n in zip(old.CATEGORIES, cnt, strict=True):
                usage[key + "_" + name] += int(n)
        selection = choices[j * len(chunk) : (j + 1) * len(chunk)]
        chars = code[lines[:, 24:]]
        for face in range(FACES):
            use = selection == face
            labels = chars[use]
            parts[Path(PEDIGREE[face][0]).stem] += int(use.sum())
            per[face] += np.bincount(record[face, labels].ravel(), minlength=3)
    assert sum(usage.values()) == per.sum() == m.N * prior.EPOCHS * 12
    assert per.sum() == sum(parts.values()) * m.LENGTH
    assert layers.shape == (FACES, N, SIDE, SIDE)
    return choices, dict(
        faces=parts,
        styles=usage,
        exposures=per.tolist(),
        columns=["structural_or_open", "new_ink", "plain_substitution"],
    )


def main(pin):
    from .learn import previous as recipe

    data = s.read("population", pin)
    assert data["selected"] >= 2
    t, b = s.begin("pens", *files(), c.check(s.path("population"), pin))
    report = old.previous.read("material", prior.MATERIAL)
    alpha = grid.Grid.load(old.previous.file(report, m.GRID), report["files"][m.GRID])
    first = prior.read("ink", s.DRAWINGS_INK)
    plain = np.fromfile(
        prior.file(first, old.ATLAS), "u1", count=N * SIDE * SIDE
    ).reshape(N, SIDE, SIDE)
    assert np.array_equal(plain, np.stack([old.plain(k) for k in alpha.keys]))
    code = np.fromfile(
        old.previous.file(report, m.CODES), "<u2", count=m.N * m.LENGTH
    ).reshape(m.N, m.LENGTH)
    assert c.digest(code.tobytes()) == first["labels"]
    points, trace = recipe.order()
    assert trace == prior.read("hands", s.STOCK)["course"]
    layers, kind = paint(alpha.keys, plain)
    choices, counts = tally(points, code, layers, kind)
    saved = {
        key: c.install(s.W / key, lambda f, v=v: f.write(v.tobytes()))
        for key, v in ((TILES, layers), (CHOSEN, choices), (ORIGIN, kind))
    }
    s.finish(
        "pens",
        t,
        b,
        files=saved,
        counts=counts,
        population=pin,
        course=trace,
        grid=first["grid"],
        names=N,
        selected=(kind == 1).sum(1).tolist(),
        missing=(kind == 2).sum(1).tolist(),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
