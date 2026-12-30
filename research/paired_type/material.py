"""Render additional lines from real Chinese training pages and a physical atlas."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter
from contextlib import ExitStack
import unicodedata

import cv2
from fontTools.ttLib import TTFont
import numpy as np
from PIL import ImageFont

from equisymbol import visual_grid as grid, line_alphabet as a
from research.printed_lines import strips as old, study as ps
from research.reading_reflow import strips as former
from research.reading_windows import study as windows
from . import study as s
from .study import c

METHOD = "95e4589587339b9d031e190d3592ed2c27ffb8807fd2a90f5469791bd08d53d3"
N = 98304
REAL = 65536
EXTRA = 384
LENGTH = 24
SEED = 30270121
IMAGES = "images.u8"
CODES = "codes.u16"
LOG = "course.jsonl.gz"
GRID = "grid.json"
F = "/usr/share/fonts/"
FACES = tuple(
    (Path(F + "opentype/noto/Noto" + p + "CJK-" + q + ".ttc"), 2)
    for p, q in (("Sans", "Regular"), ("Sans", "Bold"), ("Serif", "Regular"))
) + (
    (Path(F + "truetype/droid/DroidSansFallbackFull.ttf"), 0),
    (Path(F + "truetype/arphic/ukai.ttc"), 0),
)
COMPONENTS = ("visual_grid", "line_alphabet", "visual_terms", "line_encoder")
COMMON = "，。、！？：；…—（）“”‘’《》、【】〈〉·～％／－"
NUMBERS = "０１２３４５６７８９"


def files():
    return [
        c.check(s.A / "learning.md", METHOD),
        *("equisymbol/" + p + ".py" for p in COMPONENTS),
        s.R / "material.py",
        "radial/ilm/tokens.py",
        "radial/stream_tape.py",
        "radial/stream_actions.py",
        "radial/stream_raster.py",
        "models/glyph-stream/tiles/manifest.json",
        "models/glyph-stream/tiles/palette.bin",
        "models/glyph-stream/bytes.json",
    ]


def advance_english():
    origin = ps.read("strips", s.SCREENS)
    assert N == origin["count"] and a.alphabet_sha() == origin["alphabet"]
    return [
        c.check(ps.path("strips"), s.SCREENS),
        ps.file(origin, old.INK),
        ps.file(origin, old.CODES),
    ]


def corpus():
    # The original course enforces row count, filtered selection and the ordered document digest.
    original = former.source()
    return [
        (r["id"], "".join(" " if ch.isspace() else ch for ch in r["passage"]))
        for r in original
        if r["language"] == "zh"
    ]


def cmap(face):
    path, i = FACES[face]
    with TTFont(path, fontNumber=i) as tt:
        return {chr(n) for n, val in tt.getBestCmap().items() if val != ".notdef"}


def supply(codec):
    if codec == "gb2312":
        for n in range(0xB0, 0xF8):
            for k in range(0xA1, 0xFF):
                yield bytes((n, k)).decode(codec, errors="ignore")
    elif codec == "big5":
        for n in range(0xA4, 0xFA):
            for k in range(0x40, 0xFF):
                yield bytes((n, k)).decode(codec, errors="ignore")
    else:
        raise ValueError(codec)


def propose(pages, main):
    known = grid.lexicon()
    inventory = known.alphabet.spelling.tiles.table
    outside = set(a.codes())
    freq = Counter()
    for _, v in pages:
        freq.update(v)

    def ordered():
        yield from COMMON + NUMBERS
        yield from sorted(freq, key=lambda ch: (-freq[ch], ord(ch)))
        yield from supply("gb2312")
        yield from supply("big5")
        yield from map(chr, range(0x4E00, 0xA000))

    candidates = []
    reasons = Counter()
    for ch in ordered():
        if not ch or ch in outside:
            continue
        outside.add(ch)
        if ch.isspace() or ord(ch) < 128 or unicodedata.category(ch)[0] == "C":
            reasons["excluded"] += 1
            continue
        if ch not in main or ch not in inventory:
            reasons["unavailable"] += 1
            continue
        stamp = known.alphabet.spelling.cell(ch)
        if known.known(stamp) != ch:
            reasons["unidentified"] += 1
            continue
        candidates.append(ch)
        if len(candidates) == grid.N - 1:
            break
    vocab = set(candidates) | set(a.codes())
    return grid.slots(candidates), dict(
        rows=len(pages),
        types=len(freq),
        events=sum(freq.values()),
        included=sum(n for key, n in freq.items() if key in vocab),
        covered=sum(ch in vocab for ch in freq),
        exclusions=reasons,
        aliases=0,
    )


@lru_cache(144)
def font(face, px):
    return ImageFont.truetype(
        str(FACES[face][0]),
        px,
        index=FACES[face][1],
        layout_engine=ImageFont.Layout.BASIC,
    )


@lru_cache(300000)
def stamp(face, px, ch):
    f = font(face, px)
    mask, offset = f.getmask2(ch, mode="L", anchor="ls")
    w, h = mask.size
    arr = np.array(mask, dtype=np.uint8).reshape(h, w)
    return arr, offset, f.getlength(ch)


def paint(seq, maps, face, size, track):
    work = np.zeros((size * 4, size * (len(seq) + 8) * 2), np.uint8)
    x = 2 * size
    y = 2 * size
    missing = 0
    for ch in seq:
        where = face if ch in maps[face] else 0
        if ch not in maps[where]:
            return None, "font"
        im, (a0, b), advance = stamp(where, size, ch)
        h, w = im.shape
        if where != face:
            missing += 1
        if not ch.isspace() and not im.any():
            return None, "empty_symbol"
        u = round(x) + a0
        part = work[y + b : y + b + h, u : u + w]
        if part.shape != im.shape:
            return None, "edge"
        np.maximum(part, im, out=part)
        x += advance + track
    box = cv2.boundingRect(work)
    u, v, w, h = box
    if not w or not h:
        return None, "empty"
    return work[v : v + h, u : u + w], missing


def augment(ink, rng):
    factor = rng.uniform(0.88, 1.09)
    h = int(rng.integers(19, 29)) if rng.random() < 0.70 else 24
    tile, width = a.fit_ink(ink, height=h, scale=factor)
    offset = int(rng.integers(-1, 2))
    tile = np.roll(tile, offset, axis=0)
    if rng.random() < 0.22:
        tile = cv2.GaussianBlur(tile, (3, 3), float(rng.uniform(0.3, 0.78)))
    if rng.random() < 0.34:
        gain = rng.uniform(0.68, 1.25)
        tile = cv2.convertScaleAbs(tile, alpha=gain)
    if rng.random() < 0.18:
        tile = np.clip(
            tile.astype("i2") + rng.normal(0, rng.uniform(0.5, 4.0), tile.shape), 0, 255
        ).astype("u1")
    quality = 0
    if rng.random() < 0.31:
        quality = int(rng.integers(35, 93))
        ok, compressed = cv2.imencode(
            ".jpg", 255 - tile, [cv2.IMWRITE_JPEG_QUALITY, quality]
        )
        assert ok
        tile = 255 - cv2.imdecode(compressed, cv2.IMREAD_GRAYSCALE)
    dst = np.zeros((a.HEIGHT, a.WIDTH), "u1")
    dst[:, : tile.shape[1]] = tile
    return dst, dict(shrink=h, ink=width, jpeg=quality)


def permutations(codes, rng):
    while True:
        for i in rng.permutation(len(codes)):
            yield codes[int(i)]


def batches(pages, alphabet, maps, buffers, stats):
    tic = perf_counter()
    seen = set()
    backups = Counter()
    letters = [k for k in alphabet.keys[grid.EXT :] if k is not None]
    for extra, count, seed in ((False, N, SEED), (True, EXTRA * 2, SEED + 1)):
        rng = np.random.default_rng(seed)
        cycle = permutations(letters, rng)
        for j in range(count):
            practice = extra and j >= EXTRA
            random_string = practice if extra else j >= REAL
            index = j + N if extra else j
            word = None
            for _ in range(300):
                if random_string:
                    if word is None:
                        word = "".join(next(cycle) for _ in range(LENGTH))
                    ref = None
                else:
                    p = int(rng.integers(len(pages)))
                    key, line = pages[p]
                    if len(line) < LENGTH:
                        continue
                    start = int(rng.integers(len(line) - LENGTH + 1))
                    ref = (key, start)
                    if extra and ref in seen:
                        continue
                    word = line[start : start + LENGTH]
                if word[0].isspace() or word[-1].isspace():
                    continue
                px = int(rng.integers(16, 36))
                face = 4 if extra and j % 2 else int(rng.integers(4))
                track = float(rng.uniform(0, 1.7)) if rng.random() < 0.45 else 0.0
                raw, count0 = paint(word, maps, face, px, track)
                if raw is None:
                    if random_string:
                        raise ArithmeticError(("unprintable extension", count0))
                    stats["rejected_" + count0] += 1
                    continue
                if ref is not None:
                    seen.add(ref)
                image, values = augment(raw, rng)
                assert len(word) == LENGTH and image.shape == (32, 768)
                label = [alphabet.codes.get(c, alphabet.escape) for c in word]
                meta = dict(
                    index=index,
                    where=ref,
                    latin=False,
                    extra=extra,
                    shuffled=random_string,
                    typeset=face,
                    point=px,
                    track=track,
                    fallback=count0,
                    outside=label.count(alphabet.escape),
                    **values,
                )
                buffers[IMAGES].write(image.tobytes())
                buffers[CODES].write(np.asarray(label, dtype="<u2").tobytes())
                if not extra:
                    stats["random" if random_string else "actual"] += 1
                    stats["fallback"] += count0
                    stats["outside"] += meta["outside"]
                    stats[f"face_{face}"] += 1
                    stats["jpeg"] += bool(meta["jpeg"])
                else:
                    backups[f"face_{face}"] += 1
                yield meta
                break
            else:
                raise ArithmeticError("No legal strip")
            if j % 4096 == 4095:
                print(j + 1, round(perf_counter() - tic, 1), flush=True)
    assert len(seen) > 0 and backups["face_4"] == EXTRA


def main(pin):
    assert pin == METHOD
    t, b = s.begin(
        "material",
        *files(),
        *advance_english(),
        *[p for p, i in FACES],
        c.check(former.s.path("strips"), s.PREVIOUS),
        windows.R / "build.py",
        former.s.R / "strips.py",
        windows.path("course"),
    )
    cv2.setNumThreads(1)
    pages = corpus()
    maps = [cmap(i) for i in range(len(FACES))]
    desc, coverage = propose(pages, maps[0])
    alpha = grid.Grid.create(desc)
    code = c.save(s.W / GRID, desc)
    assert alpha == grid.Grid.load(s.W / GRID, code)
    meta = Counter()
    with ExitStack() as context:
        buf = {k: context.enter_context((s.W / k).open("xb")) for k in (IMAGES, CODES)}
        ledger = c.rows(s.W / LOG, batches(pages, alpha, maps, buf, meta))
    fileset = {k: c.sha(s.W / k) for k in (IMAGES, CODES)}
    fileset.update({GRID: code, LOG: ledger})
    assert (s.W / IMAGES).stat().st_size == (N + 2 * EXTRA) * 32 * 768
    names = np.fromfile(s.W / CODES, dtype="<u2").reshape(N + 2 * EXTRA, LENGTH)
    assert names.min() > 0 and names.max() < grid.SIZE
    all_shapes = np.bincount(names[REAL:N].ravel(), minlength=grid.SIZE)
    assert all_shapes[alpha.escape] == 0
    assert all(
        v >= 96 for i, v in enumerate(all_shapes) if i >= grid.EXT and i != alpha.escape
    )
    assert meta["actual"] == REAL and meta["random"] == N - REAL
    s.finish(
        "material",
        t,
        b,
        files=fileset,
        coverage=coverage,
        samples=meta,
        images=N,
        diagnostic=2 * EXTRA,
        literal=alpha.escape,
        sizes=[a.HEIGHT, a.WIDTH],
        min_balanced=96,
        input_sha=sha256(names[:N].tobytes()).hexdigest(),
    )
    print(coverage, meta, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
