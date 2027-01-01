"""Fresh public optical practice. The line sampler never opens development print."""

from collections import Counter
import sys

import cv2
import numpy as np

from equisymbol import line_alphabet as a, visual_grid as g
from research.paired_type import material as zh
from research.printed_lines import strips as en
from . import corpus as d, study as s, reserve as ro
from .study import c

N = 98304
COLS = 73
X = "line-ink.u8"
Y = "line-labels.u16"
LEDGER = "lines.jsonl.gz"
SOURCE = [
    "research/paired_type/material.py",
    "research/printed_lines/strips.py",
    "equisymbol/visual_grid.py",
    "equisymbol/line_alphabet.py",
    "equisymbol/visual_terms.py",
    "radial/ilm/tokens.py",
]


def jitter_latin(rng):
    # Practice typography and syntax on the printable Latin inventory.
    n = int(rng.integers(8, 61))
    key = rng.integers(33, 127, n)
    letters = [chr(x) for x in key]
    for i in range(2, n - 1, 5):
        if rng.random() < 0.76:
            letters[i] = " "
    return "".join(letters)


def english(rng, stats, fonts):
    sample = [i for i, (_, weight) in enumerate(fonts) for _ in range(weight)]
    texts = [v for v in d.strings("en") if len(v) >= 5]
    stats["training_fields"] = len(texts)
    limits = {i: d.font_chars(path, 0) for i, (path, _) in enumerate(fonts)}
    for j in range(N):
        for _ in range(100):
            index = int(rng.integers(len(texts)))
            if j < 90112:
                start, part = en.phrase_pick(texts[index], rng)
                source = (index, start)
            else:
                source = None
                part = jitter_latin(rng)
            face = sample[int(rng.integers(len(sample)))]
            size = int(rng.integers(15, 36))
            if not set(part) <= limits[face]:
                stats["retry_font"] += 1
                continue
            try:
                image, width = en.render(part, fonts[face][0], size, rng)
            except ValueError as err:
                if str(err) != "Missing or truncated print":
                    raise
                stats["retry_empty"] += 1
                continue
            yield part, image, dict(source=source, face=face, size=size, extent=width)
            break
        else:
            raise ValueError("No printable English samples")


def chinese(rng, stats, grid):
    docs = [p for p in d.strings("zh") if len(p) >= 12]
    stats["training_fields"] = len(docs)
    maps = [zh.cmap(i) for i in range(len(zh.FACES))]
    inventory = [ch for ch in grid.keys[g.EXT :] if ch and ch in maps[0]]
    cycle = zh.permutations(inventory, rng)
    stats["coverage_types"] = len(inventory)
    for j in range(N):
        for _ in range(128):
            if j < 65536:
                pid = int(rng.integers(len(docs)))
                value = docs[pid]
                length = min(len(value), int(rng.integers(15, 28)))
                pos = int(rng.integers(len(value) - length + 1))
                part = value[pos : pos + length]
                if part != part.strip():
                    continue
                source = (pid, pos)
            else:
                source = None
                part = "".join(next(cycle) for _ in range(24))
            face = int(rng.choice(5, p=[0.29, 0.15, 0.29, 0.18, 0.09]))
            size = int(rng.integers(16, 37))
            track = float(rng.uniform(0, 1.65)) if rng.random() < 0.4 else 0.0
            crop, sub = zh.paint(part, maps, face, size, track)
            if crop is None:
                stats["retry_" + sub] += 1
                continue
            image, values = zh.augment(crop, rng)
            stats["fallback_cells"] += sub
            yield (
                part,
                image,
                dict(source=source, face=face, size=size, tracking=track, **values),
            )
            break
        else:
            raise ValueError("No printable Chinese samples")


def check(y):
    assert y.shape == (2 * N, COLS) and y.min() == 0 and y.max() < g.SIZE
    assert np.array_equal(y[:, 1:] != 0, np.arange(COLS - 1) < y[:, :1])
    repeats = ((y[:, 2:] > 0) & (y[:, 2:] == y[:, 1:-1])).sum(1)
    assert min(y[:, 0]) >= 1 and np.max(y[:, 0] + repeats) <= a.WIDTH // a.STRIDE


def main(pin):
    fonts = en.faces()
    paths = [p for p, _ in fonts + list(zh.FACES)]
    t, b = s.begin(
        "strips",
        s.R / "corpus.py",
        s.R / "lines.py",
        s.R / "reserve.py",
        *s.TILES,
        *SOURCE,
        *paths,
        c.check(s.path("reservation"), pin),
    )
    assert not set(map(c.sha, paths)) & {c.sha(v[0]) for v in ro.FACES.values()}
    cv2.setNumThreads(1)
    reserve = s.read("reservation", pin)
    grid = g.Grid.load(s.W / ro.GRID, reserve["files"][ro.GRID])
    stats = {k: Counter() for k in s.LANG}
    y = np.zeros((2 * N, COLS), "<u2")
    files = {}

    def generate(out):
        for k, lang in enumerate(s.LANG):
            rng = np.random.default_rng(s.SEED + k + 1)
            count = stats[lang]
            iterator = (
                english(rng, count, fonts) if not k else chinese(rng, count, grid)
            )
            for j, (part, pic, m) in enumerate(iterator):
                i = N * k + j
                value = [grid.codes.get(ch, grid.escape) for ch in part]
                assert (
                    pic.shape == (a.HEIGHT, a.WIDTH)
                    and pic.any()
                    and pic.dtype == np.uint8
                )
                assert 1 < len(value) < COLS
                y[i, : 1 + len(value)] = [len(value), *value]
                count["lines"] += 1
                count["source" if m["source"] else "coverage"] += 1
                count["cells"] += len(part)
                count["escape"] += value.count(grid.escape)
                raw = pic.tobytes()
                out.write(raw)
                if (i + 1) % 8192 == 0:
                    print(
                        "lines", i + 1, 2 * N, round(c.cost(t)["wall_s"], 2), flush=True
                    )
                yield dict(
                    ordinal=i,
                    lang=lang,
                    labels=c.digest(y[i].tobytes()),
                    image_sha256=c.digest(raw),
                    **m,
                )
            assert count["lines"] == N

    def save(stream):
        files[LEDGER] = c.rows(s.W / LEDGER, generate(stream))

    files[X] = c.install(s.W / X, save)
    check(y)
    assert (s.W / X).stat().st_size == 2 * N * a.HEIGHT * a.WIDTH
    files[Y] = c.install(s.W / Y, lambda f: f.write(y.tobytes()))
    stats["nonblank_types"] = len(np.unique(y[:, 1:])) - 1
    s.finish("strips", t, b, reservation=pin, stats=stats, files=files)


if __name__ == "__main__":
    main(*sys.argv[1:])
