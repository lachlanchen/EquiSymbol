"""Fit-only paired typography. One layout contains exactly a permutation of the other."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import random
import os
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from PyQt5.QtGui import QFont, QFontInfo, QFontMetricsF
from PyQt5.QtWidgets import QApplication

from research import train_stream_regions as original
from research import train_stream_contrast as typography
from research import fetch_stream_neighbors as src
from research.check_stream_open_neighbors import adjacent
from research.emit_stream_inline import cpu, receipt
from research.stream_inline_material import enclosure
from research.stream_legend import sha, read, write

HERE = "research/prepare_stream_neighbors.py"
SEED = 20261222
VOTES = "5b5e6869aba67c504092429a9d9b6bab2eec01bcc7c5178308e6e17e6ba57dc5"
PARENT = Path("models/glyph-stream/reading/scalar/regions.safetensors")
CALIBRATION = Path("evidence/stream-v1/inline/switch/fit.json")
CONFIG = "23e4a6c87ee303f703c59d8c0f2fb27dbea4a787c76ef5bb2bbcb5bd6847c0c0"
STEPS = 4096
SAMPLES = 6
ARMS = ("spaced", "adjacent")
ORDERS = ("common", *ARMS)
BATCH = SAMPLES * 2
H, W = original.H, original.W
DATA = src.HOME / "pairs"
PUB = src.PUBLIC
OUT = PUB / "training.json"
IMAGE = "ink.u8"
MASK = "targets.u8"
NMAX = 4
ISSUE = "a33577126a4498d76a1f580a67b4b9bc9d7ccf5dbef6b6b1054c604ed47e2410"


def pins():
    assert __debug__ and sha(PUB / "design.md") == src.DESIGN
    assert sha(original.FIT) == ISSUE and sha(PARENT) == VOTES and sha(CALIBRATION) == CONFIG
    assert read(CALIBRATION)["votes"] == VOTES
    body = original.bindings()
    assert body == read(original.FIT)["inputs"]
    return dict(
        study=src.DESIGN,
        source=ISSUE,
        release=VOTES,
        config=CONFIG,
        bindings=body,
        code={k: sha(k) for k in (HERE, src.HERE, "research/check_stream_open_neighbors.py")},
    )


@dataclass(frozen=True)
class Part:
    pixels: np.ndarray
    box: tuple | None

    @property
    def width(self):
        return self.pixels.shape[1]


def put(sheet, parts, x):
    a = sheet.copy()
    boxes = []
    for piece in parts:
        w = piece.width
        a[:, x : x + w] = piece.pixels
        if piece.box is not None:
            i, j, r, b = piece.box
            boxes.append((i + x, j, r + x, b))
        x += w
    return a, boxes


def check(a, b, p, q):
    if not 2 <= len(p) == len(q) <= NMAX:
        raise ValueError("target count")
    if not np.array_equal(np.bincount(a.ravel(), minlength=256), np.bincount(b.ravel(), minlength=256)):
        raise ValueError("different histogram")
    for (i, j, r, s), (u, v, w, z) in zip(p, q, strict=True):
        if j != v or s != z or r - i != w - u or not np.array_equal(a[j:s, i:r], b[v:z, u:w]):
            raise ValueError("picture changed")
    for left, right in zip(p, p[1:]):
        if right[0] - left[2] < 13:
            raise ValueError("close control")
    return sum(adjacent(q, j) for j in range(len(q)))


def twins(base, start, drawings, texts, break_at):
    """One complete text block between neighbours, or the blocks around the run."""
    if len(texts) + 1 != len(drawings) or not 0 <= break_at <= len(texts):
        raise ValueError("alternation")
    intermixed = []
    for image, block in zip(drawings[:-1], texts, strict=True):
        intermixed.extend((image, block))
    intermixed.append(drawings[-1])
    together = texts[:break_at] + drawings + texts[break_at:]
    end = start + sum(p.width for p in together)
    if not 0 <= start < end <= base.shape[1]:
        raise ValueError("clipped row")
    spaced, free = put(base, intermixed, start)
    run, close = put(base, together, start)
    count = check(spaced, run, free, close)
    return spaced, free, run, close, count


def letter_block(r, f, metrics, phrase, space, base, height):
    i = 0
    n = r.randint(13, max(16, height + 1))
    while i < len(phrase) and metrics.horizontalAdvance(phrase[:i]) < n:
        i += 1
    raw = phrase[:i]
    width = max(13, round(metrics.horizontalAdvance(raw)) + 1)
    if width > space:
        return
    a = typography.render(width, H, [(0, base, raw, False)], f, None, None, None, True)
    if not np.any(a < 180):
        return
    return Part(a, None)


def image_block(corpus, f, size, base, max_w):
    r = corpus.r
    a = corpus.source.inline(
        f if isinstance(f, int) else r.randrange(5), r.choice(corpus.source.letters)
    )
    h = r.choice((size, size, round(size * r.uniform(0.73, 1.07))))
    w = int(np.clip(round(h * a.shape[1] / a.shape[0]), 7, max_w))
    if r.random() < 0.45:
        w = r.randint(max(6, int(0.82 * size)), min(max_w, int(size * 1.1)))
    if r.random() < 0.2:
        a = cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, r.randint(43, 96)])[1], 0)
    tile = cv2.resize(
        a,
        (w, h),
        interpolation=r.choices(
            [cv2.INTER_LINEAR, cv2.INTER_AREA, cv2.INTER_CUBIC, cv2.INTER_NEAREST], [6, 3, 2, 1]
        )[0],
    )
    t = enclosure(tile < 180)
    if t is None or t[2] - t[0] < 2 or t[3] - t[1] < 2:
        return
    x = r.randrange(3)
    y = base - h + r.randint(-2, 2)
    p = np.full((H, w + x + r.randrange(3)), 255, np.uint8)
    p[y : y + h, x : x + w] = tile
    return Part(p, (x + t[0], y + t[1], x + t[2], y + t[3]))


def owned_sites(boxes):
    """A thin object must also have a reportable centre on the 4px grid."""
    predicted = set()
    for i, (x, y, r, b) in enumerate(boxes):
        c = (4 * ((x + r) // 8) + 2, 4 * ((y + b) // 8) + 2)
        if c in predicted or any(
            k != i and u <= c[0] < a and v <= c[1] < d for k, (u, v, a, d) in enumerate(boxes)
        ):
            return False
        predicted.add(c)
    return True


def make_pair(corpus, r, n, latin, stats):
    assert corpus.r is r and corpus.source.r is r
    source = corpus.en if latin else corpus.zh

    def excerpt():
        line = r.choice(source)
        return line[r.randrange(len(line) - 17) :][:45]

    for _ in range(150):
        size = r.randint(19, {2: 41, 3: 34, 4: 24}[n])
        face = r.choice(typography.LATIN if latin else typography.HAN)
        if isinstance(face, int):
            f = typography.font(face, size)
        else:
            f = QFont(face)
            f.setPixelSize(size)
            if QFontInfo(f).family() != face:
                raise ValueError("font drift")
        base = r.randint(size + 8, 86)
        metrics = QFontMetricsF(f)
        pitch = max(size + 3, round(r.uniform(1.02, 1.37) * metrics.height()))
        ink = [image_block(corpus, face, size, base, round(size * 1.25)) for _ in range(n)]
        if any(x is None for x in ink):
            continue
        text = [letter_block(r, f, metrics, excerpt(), 2 * size + 6, base, size) for _ in range(n - 1)]
        if any(x is None for x in text):
            continue
        w = sum(b.width for b in ink + text)
        if w > W - 10:
            continue
        x = r.randint(5, W - w - 5)
        rows = [(x - 1, base, excerpt(), True), (x + w + 1, base, excerpt(), False)]
        for y in range(base - 4 * pitch, base + 6 * pitch, pitch):
            if 0 <= y <= H + size and base != y:
                rows.append((-r.randrange(size), y, excerpt(), False))
        sheet = typography.render(W, H, rows, f, None, None, None, True)
        # Preserve every adjacent line through every permutation by treating a
        # specified band of ordinary letters as one piece of movable type.
        bandlo = max(0, base - size - 6)
        bandhi = min(H, base + max(6, round(metrics.descent()) + 3))
        neighbour = sheet[:, x : x + w]
        spaced, p, run, q, amount = twins(sheet, x, ink, text, r.randrange(n))
        if amount < 2 or not owned_sites(p) or not owned_sites(q):
            continue
        for a in (spaced, run):
            a[:bandlo, x : x + w] = neighbour[:bandlo]
            a[bandhi:, x : x + w] = neighbour[bandhi:]
        if amount != check(spaced, run, p, q):
            raise ValueError("adjacent count")
        stats["close"] += amount
        stats["objects"] += n
        stats["multi_" + ("en" if latin else "zh")] += 1
        stats[f"count_{n}"] += 1
        return spaced, p, run, q
    raise ValueError("failed to place pictures")


def slices(path=DATA, mode="r", steps=STEPS):
    shape = (steps, len(ORDERS), SAMPLES)
    return (
        np.memmap(path / IMAGE, mode=mode, dtype="u1", shape=(*shape, H, W)),
        np.memmap(path / MASK, mode=mode, dtype="u1", shape=(*shape, NMAX, 4)),
    )


def batch(images, marks, g, r, counter):
    marks.fill(0)
    for i in range(SAMPLES):
        a, box = g.draw()
        if box:
            marks[0, i, 0] = box
            counter["single"] += 1
        else:
            counter["none"] += 1
        q = r.random()
        if q < 0.15:
            u, v = (box[1], box[3]) if box else (H // 3, H * 2 // 3)
            a[: max(0, u - r.randrange(15))] = 255
            a[min(H, v + r.randrange(15)) :] = 255
        elif q < 0.18:
            a = np.clip(255 - (255 - a) * 0.74, 0, 255).astype("u1")
        images[0, i] = a
        n = r.choices([2, 3, 4], [4, 3, 2])[0]
        spaced, p, run, q = make_pair(g, r, n, r.random() < 0.33, counter)
        images[1, i] = spaced
        images[2, i] = run
        marks[1, i, :n] = p
        marks[2, i, :n] = q


def check_samples(images, marks):
    if images.ndim != 5 or marks.shape != (*images.shape[:3], NMAX, 4):
        raise ValueError("sample dimensions")
    stats = Counter()
    for i, (pixels, labels) in enumerate(zip(images, marks, strict=True)):
        for j in range(SAMPLES):
            paired = []
            for k in range(len(ORDERS)):
                b = []
                for raw in labels[k, j].tolist():
                    x, y, u, v = raw
                    if u == 0:
                        if any(raw):
                            raise ValueError("padding")
                        continue
                    if not (0 <= x < u <= W and 0 <= y < v <= H):
                        raise ValueError("bounds")
                    crop = pixels[k, j, y:v, x:u]
                    if k and enclosure(crop < 180) != [0, 0, u - x, v - y]:
                        raise ValueError("ink boundary")
                    # Every object has at least its nearest site, with no duplicate centre.
                    b.append(raw)
                if len(set(((x + u) // 8, (y + v) // 8) for x, y, u, v in b)) != len(b):
                    raise ValueError("duplicate centres")
                if k == 0:
                    if len(b) > 1:
                        raise ValueError("original multiplicity")
                    stats["single" if b else "none"] += 1
                else:
                    paired.append(b)
            total = check(pixels[1, j], pixels[2, j], *paired)
            if total < 2:
                raise ValueError("no neighbours")
            stats["close"] += total
            stats["objects"] += len(paired[0])
    return stats


def run(pin, mode):
    cg = cpu()
    start = perf_counter()
    assert pin == src.DESIGN and mode in ("smoke", "fit")
    smoke = mode == "smoke"
    if not smoke and (OUT.exists() or DATA.exists()):
        raise FileExistsError("sealed")
    sig = pins()
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication([])
    assert app
    g = original.source(smoke)
    g.source.r = g.r = r = random.Random(SEED + int(smoke))
    size = 32 if smoke else STEPS
    ctr = Counter()
    src.HOME.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=src.HOME) as stage:
        d = Path(stage)
        pair, marks = slices(d, "w+", size)
        for i in range(size):
            batch(pair[i], marks[i], g, r, ctr)
            if (i + 1) % 512 == 0:
                print(i + 1, ctr, round(perf_counter() - start, 1), flush=True)
        pair.flush()
        marks.flush()
        del pair, marks
        count = check_samples(*slices(d, "r", size))
        assert (
            all(ctr[k] == v for k, v in count.items()) and ctr["single"] + ctr["none"] == size * SAMPLES
        )
        tags = np.array(sorted(g.source.held), dtype="<u4")
        (d / "heritage.u32").write_bytes(tags.tobytes())
        files = {k: sha(d / k) for k in (IMAGE, MASK, "heritage.u32")}
        print(mode, ctr, count, len(tags), files, flush=True)
        if smoke:
            return
        assert pins() == sig
        d.rename(DATA)
    write(
        OUT,
        dict(
            inputs=sig,
            files=files,
            verified=count,
            created=ctr,
            draws=g.source.usage,
            heritage_candidates=len(tags),
            corpus=g.tally,
            samples=SAMPLES,
            steps=size,
            seed=SEED,
            order=ORDERS,
            per_arm=size * BATCH,
            unit=receipt(cg, start),
        ),
    )
    print(sha(OUT), flush=True)


def verify(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("supply training digest")
    record = read(OUT)
    assert record["inputs"] == pins() and list(ORDERS) == record["order"]
    assert record["steps"] == STEPS and record["samples"] == SAMPLES
    assert set(record["files"]) == {IMAGE, MASK, "heritage.u32"}
    for k, v in record["files"].items():
        assert sha(DATA / k) == v
    return record


if __name__ == "__main__":
    run(*sys.argv[1:])
