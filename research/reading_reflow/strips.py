"""Learn a scanner from real passages. No reader answers enter the strip compositor."""

import hashlib
import io
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageFont

from equisymbol import page_flow as flow, visual_cache, window_system
from radial.ilm.paper import BookInput
from research.answer_transfer.printer import Typesetter
from research.reading_windows import build

from . import study as s
from .study import c, old

METHOD = "66d830c6be6a8a1f0f59974cffac2dd354385f9a05edf0323a2e2dd73941d91f"
EACH = 65536
N = 2 * EACH
W = 896
M = 24
ROOT = Path("/usr/share/fonts")
FACES = [
    (
        "truetype/liberation/LiberationSans-Regular.ttf",
        0,
        "4659bc0c58c5028dd488ec928d41d9265db43d9b669fc14ca8b0832daca7b144",
    ),
    (
        "truetype/liberation/LiberationSerif-Regular.ttf",
        0,
        "705903ae1382f0150f115d6f10a30f5b2f3d6ade649c474afe6366c39174fb65",
    ),
    (
        "truetype/dejavu/DejaVuSans.ttf",
        0,
        "ae7b7855e115a5966d8b1b3f80f254ccc117ec86f9965e202ee2940453837280",
    ),
    (
        "opentype/noto/NotoSansCJK-Regular.ttc",
        2,
        "b76b0433203017ca80401b2ee0dd69350349871c4b19d504c34dbdd80541690a",
    ),
    (
        "opentype/noto/NotoSansCJK-Bold.ttc",
        2,
        "faa5f3656a78b2e2d450d27fe8382c778bc2b6bb5ea29c986664a6a435056ceb",
    ),
    (
        "truetype/droid/DroidSansFallbackFull.ttf",
        0,
        "acb6440a713d880a13a21b468ba7cd43f5a2b2934972e51be791c880730777b8",
    ),
]
SIZES = (20, 23, 26, 28, 31, 34)
BASE = "ink.raw"
ARRAYS = {"labels.npy": (N, M), "geometry.npy": (N, M, 2), "origins.npy": (N, 8)}


def method():
    return [c.check(s.A / "learning.md", METHOD), s.R / "strips.py"]


def optics():
    return (
        [
            s.E / (k + ".py")
            for k in (
                "window_system",
                "visual_features",
                "visual_cache",
                "visual_moments",
                "page_flow",
                "phrase_system",
                "alphabet_lines",
            )
        ]
        + [s.E / (k + ".cpp") for k in ("flow_planes", "visual_runs", "flow_runs")]
        + [
            c.check(old.W / "release.json", s.PIN),
            c.check(old.DEEP, old.READER),
            old.path("course"),
            old.R / "build.py",
            "radial/ilm/paper.py",
            "research/answer_transfer/printer.py",
        ]
    )


def fonts():
    faces = []
    for p, ix, pin in FACES:
        file = c.check(ROOT / p, pin)
        with TTFont(file, fontNumber=ix) as font:
            codes = set(font.getBestCmap())
        line = []
        for size in SIZES:
            printer = Typesetter.__new__(Typesetter)
            printer.font = ImageFont.truetype(str(file), size, index=ix)
            printer.codes = codes
            line.append(printer)
        faces.append(line)
    return faces


def paint(stamps, tracking, shrink, quality):
    advances = np.asarray([st.advance + tracking for st in stamps])
    x = np.cumsum(advances) - advances + 20.0
    centers = x + advances / 2
    src = np.zeros((80, int(np.ceil(40.0 + advances.sum()))), np.uint8)
    for start, st in zip(x, stamps):
        h, w = st.paint.shape
        px = round(start) + st.offset[0]
        py = 51 + st.offset[1]
        pane = src[py : py + h, px : px + w]
        np.maximum(pane, st.paint, out=pane)
    gray = 255 - src
    ratio = 1.0
    if quality:
        width = round(gray.shape[1] * shrink)
        image = Image.fromarray(gray).resize(
            (width, round(80 * shrink)), Image.Resampling.BILINEAR
        )
        fp = io.BytesIO()
        image.save(fp, format="JPEG", quality=quality)
        gray = np.asarray(Image.open(io.BytesIO(fp.getvalue())))
        ratio = width / src.shape[1]
    return gray, np.column_stack([centers, advances]) * ratio


def cut(gray, points):
    try:
        scan, adjusted = flow.bands(gray)
    except ValueError:
        return "measure"
    if len(scan.boxes) != 1:
        return "rows"
    left, _, right, _, active, length = map(int, scan.boxes[0])
    if length > W - 2:
        return "wide"
    geom = np.array(points, copy=True)
    geom[:, 0] -= left
    geom *= active / (right - left)
    geom[:, 0] += 12
    # Check both possible translation phases after rounding storage to single precision.
    geom = geom.astype(np.float32)
    x = geom[:, 0]
    if x[0] < 4 or x[-1] >= length - 4:
        return "out"
    if not np.all(np.diff(x) >= 2):
        return "collision"
    _, grid, fast = next(flow.grids(scan, adjusted))
    assert grid.shape == (1, 32, length) and grid.dtype == np.uint8 and grid.any()
    out = np.zeros((32, W), np.uint8)
    out[:, :length] = grid[0]
    return out, geom, fast


def physical(chars):
    obj = window_system.Reader.load(sha256=s.PIN).system
    spelling = BookInput("trained").symbols.alphabet.spelling
    table = {
        visual_cache.identity(g): int(cl)
        for g, cl in zip(obj.register, obj.space.labels.tolist())
    }
    names = {
        x: table.get(visual_cache.identity(spelling.cell(x)), -1) for x in sorted(chars)
    }
    assert names[" "] == 0 and len(obj.space.keys) < 65536
    initial = c.digest(obj.space.keys.cpu().contiguous().numpy().tobytes())
    return names, len(obj.space.keys), initial


def source():
    lesson = old.read("course", s.COURSE)
    train = build.filtered()[0]["train"]
    assert len(train) == 162549
    u = hashlib.sha256()
    for row in train:
        u.update(row["id"].encode())
    assert u.hexdigest() == lesson["source_order"]["train"]
    return train


def draw(f, train, labels, geometry, origin, printers, ids):
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    stage = Counter()
    accepted = Counter()
    used = set()
    for language_index, lang in enumerate(s.LANG):
        records = [i for i, v in enumerate(train) if v["language"] == lang]
        assert records
        pos = 0
        while pos < EACH:
            assert stage[lang + "_try"] < EACH * 12
            stage[lang + "_try"] += 1
            index = records[rng.integers(len(records))]
            text = train[index]["passage"]
            if len(text) < M:
                stage[lang + "_short"] += 1
                continue
            start = int(rng.integers(len(text) - M + 1))
            if rng.integers(4) == 0:
                start = int(rng.integers(2)) * (len(text) - M)
            run = text[start : start + M]
            if run[0].isspace() or run[-1].isspace():
                stage[lang + "_boundary"] += 1
                continue
            y = [ids[x] for x in run]
            if min(y) < 0:
                stage[lang + "_unknown"] += 1
                continue
            fi = int(rng.integers(3)) + language_index * 3
            si = int(rng.integers(len(SIZES)))
            marks = [printers[fi][si].stamp(c) for c in run]
            if any(st is None for st in marks):
                stage[lang + "_font"] += 1
                continue
            tracking = float(rng.uniform(0.0, 2.0) if rng.integers(2) else 0.0)
            q = int(rng.integers(47, 91) if rng.integers(2) else 0)
            shrink = float(rng.uniform(0.65, 0.95) if q else 1.0)
            data = cut(*paint(marks, tracking, shrink, q))
            if isinstance(data, str):
                stage[lang + "_" + data] += 1
                continue
            raw, points, fast = data
            assert len(y) == M
            row = language_index * EACH + pos
            labels[row] = y
            geometry[row] = points
            origin[row] = index, start, fi, si, tracking, shrink, q, fast
            f.write(raw.tobytes())
            used.add(index)
            pos += 1
            accepted[lang + ("_jpeg" if q else "_clean")] += 1
            accepted[lang + "_face" + str(fi)] += 1
            accepted[lang + "_gaps"] += y.count(0)
            accepted[lang + "_terminal"] += int(start in (0, len(text) - M))
            accepted[lang + "_fallback"] += int(not fast)
            if pos % 8192 == 0:
                print(lang, pos, dict(stage), flush=True)
    assert f.tell() == N * 32 * W
    return dict(attempts=dict(stage), accepted=dict(accepted), questions=len(used))


def main(pin):
    t, b = s.begin("strips", s.path("reserve"), *method(), *optics())
    reservation = s.read("reserve", pin)
    b.update(c.pins([ROOT / p for p, _, _ in FACES]))
    files, alpha = build.dependency()
    b.update(c.pins([*files.values(), *alpha]))
    train = source()
    chars = set()
    for item in train:
        chars.update(item["passage"])
    ids, directions, hashes = physical(chars)
    print(
        len(train),
        len(chars),
        sum(i >= 0 for i in ids.values()),
        directions,
        flush=True,
    )
    usable = {x for x, i in ids.items() if i >= 0}
    for language_index in s.LANG:
        assert (
            sum(
                r["language"] == language_index and set(r["passage"]) <= usable
                for r in train
            )
            > 0
        )
    printers = fonts()
    labels = np.empty(ARRAYS["labels.npy"], dtype="<u2")
    geometry = np.empty(ARRAYS["geometry.npy"], dtype="<f4")
    origins = np.empty(ARRAYS["origins.npy"], dtype="<f8")
    summary = {}

    def paint_all(f):
        summary.update(draw(f, train, labels, geometry, origins, printers, ids))

    h = {BASE: c.install(s.W / BASE, paint_all)}
    for k, x in zip(ARRAYS, [labels, geometry, origins]):
        h[k] = c.install(s.W / k, lambda f: np.save(f, x, allow_pickle=False))
    assert labels.max() < directions
    counts = np.bincount(labels.reshape(-1), minlength=directions)
    s.finish(
        "strips",
        t,
        b,
        reservation=pin,
        confirmed=reservation["confirmed"],
        files=h,
        training=len(train),
        characters=len(chars),
        unregistered=len(chars) - len(usable),
        bands=N,
        locations=int(labels.size),
        directions=directions,
        direction_sha256=hashes,
        distinct=int(np.count_nonzero(counts)),
        positive_minimum=int(counts[counts > 0].min()),
        **summary,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
