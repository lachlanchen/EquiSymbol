"""Build training-only original and composite single lines from the established split."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

import cv2
import numpy as np
from radial import stream_run_camera as vision
from research import assemble_stream_runs as enrol
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

SOURCES = "4a50ba7c21070ca102bb206cda17c09d0c73f75e69ee1bb44789bf853cda8246"
HERE = "research/prepare_stream_run_camera.py"
DIR = enrol.DIR / "examples"
OUT = enrol.PUB / "examples.json"
SETS = {"train": 131072, "cal": 8192}
SEED = enrol.SEED
sign = enrol.sign
layout = enrol.layout


def bind(pin):
    if pin != SOURCES or sha(enrol.OUT) != SOURCES:
        raise ValueError("No committed source release")
    assert read(enrol.OUT)["bindings"] == enrol.bind(enrol.RULE)
    return dict(
        roster=pin,
        script=sha(HERE),
        seed=SEED,
        sets=SETS,
        layout=enrol.LAYOUT,
        library=layout.ATLAS,
        artists=layout.FIRST,
    )


def load_sources():
    layout.check(enrol.LAYOUT)
    bank, keys = sign.signs(layout.FIRST)
    mark = {}
    for k, i, g in sign.history("fit"):
        mark[i] = (sign.ORDER.index(k), g)
    groups = {}
    for key, t in enumerate(sign.ORDER):
        for cal in (0, 1):
            indices = np.flatnonzero((keys[:, 0] == key) & (keys[:, 2] == cal))
            if t == "type":
                values = [255 - bank[i] for i in indices]
            else:
                values = []
                for i in indices:
                    j = int(keys[i, 1])
                    assert mark[j][0] == key
                    values.append(mark[j][1])
            assert values
            groups[t, cal] = values
    del mark
    file = layout.MATERIAL
    page_ids = read(file / "page_ids.json")
    pages = np.memmap(file / "pages.u8", dtype="u1", mode="r", shape=(len(page_ids), 48, 48))
    proportions = np.fromfile(file / "page_aspects.f32", dtype="<f4")
    assert len(pages) == len(proportions) and np.isfinite(proportions).all()
    for cal in (0, 1):
        ids = [i for i, v in enumerate(page_ids) if v["cal"] == cal]
        groups["print", cal] = [(255 - pages[i], float(proportions[i])) for i in ids]
        groups["books", cal] = []
        groups["strips", cal] = []
    assert not (
        {(v["source"], v["doc"]) for v in page_ids if v["cal"]}
        & {(v["source"], v["doc"]) for v in page_ids if not v["cal"]}
    )
    col = {}
    for row, marks in enrol.plates.marked_sources("fit", enrol.PLATES):
        key = row["id"]
        assert key not in col
        cal = int(int(sign.h(("band-v1/" + key).encode()), 16) % 9 == 0)
        col[key] = cal
        m = np.asarray(enrol.plates.acquire(row))
        groups["books", cal].append((m, [r["box"] for r in marks]))
    for row, im, boxes in enrol.scans("fit"):
        groups["strips", col[row["family"]]].append((vision.plane(im), row["vertical"], boxes))
    counts = {name: [len(groups[name, cal]) for cal in (0, 1)] for name, part in groups if not part}
    assert all(min(v) > 0 for v in counts.values())
    print("fit and cal", counts, flush=True)
    return groups, counts


def crop_negative(g, marks, rng):
    h, w = g.shape
    if rng.random() < 0.7:
        for _ in range(10):
            nw = int(rng.integers(140, max(141, w * 3 // 5)))
            nh = int(rng.integers(130, max(131, h // 2)))
            x = int(rng.integers(0, w - nw + 1))
            y = int(rng.integers(0, h - nh + 1))
            if any(u < x + nw and y < v and x < r and t < y + nh for u, t, r, v in marks):
                continue
            q = g[y : y + nh, x : x + nw]
            if np.mean(q < 170) > 0.03:
                return q
    return g


def assemble(images, vertical, rng, style):
    n = len(images)
    if style in ("square", "equal"):
        # No ambiguous page-to-character labels from a transcript.
        d = 48
        long = np.concatenate(
            [cv2.resize(im, (d, d), interpolation=cv2.INTER_NEAREST) for im in images],
            axis=int(vertical),
        )
        if style == "square":
            long = cv2.resize(long, (96, 96), interpolation=cv2.INTER_LANCZOS4)
        return long, np.arange(1, n, dtype=np.float64) / n
    if style not in ("loose", "crowded"):
        raise ValueError(style)
    H = 72
    offset = int(rng.integers(0, 18))
    spaces = []
    items = []
    for i, im in enumerate(images):
        width = int(rng.integers(28, 108))
        extent = int(rng.integers(37, H + 1))
        # Include squeezed signs with almost no margins.
        if style == "crowded" and rng.random() < 0.55:
            y, x = np.where(im < 175)
            if len(x):
                im = im[int(y.min()) : int(y.max()) + 1, int(x.min()) : int(x.max()) + 1]
        target = (extent, width) if vertical else (width, extent)
        plane = cv2.resize(im, target, interpolation=int(rng.choice([0, 1, 2, 3, 4])))
        pad = int(rng.integers(0, 32)) if style == "loose" else int(rng.integers(0, 6))
        items.append((offset, int(rng.integers(0, H - extent + 1)), plane))
        offset += width
        if i + 1 < n:
            spaces.append(offset + pad / 2.0)
        offset += pad
    canvas = np.full((offset, H) if vertical else (H, offset), 255, dtype=np.uint8)
    for at, across, patch in items:
        x, y = (across, at) if vertical else (at, across)
        h, w = patch.shape
        canvas[y : y + h, x : x + w] = patch
    return canvas, np.asarray(spaces) / offset


def photometry(g, rng):
    # Avoid changing any source raster in place.
    t = g
    if rng.random() < 0.18:
        kernel = np.ones((2, 2), np.uint8)
        t = (cv2.erode if rng.random() < 0.8 else cv2.dilate)(t, kernel)
    if rng.random() < 0.25:
        t = cv2.GaussianBlur(t, (3, 3), float(rng.uniform(0.45, 1.35)))
    if rng.random() < 0.16:
        h, w = t.shape
        t = cv2.resize(
            t,
            (max(9, int(w * rng.uniform(0.4, 1.55))), max(9, int(h * rng.uniform(0.4, 1.55)))),
            interpolation=cv2.INTER_AREA,
        )
    if rng.random() < 0.18:
        t = cv2.convertScaleAbs(t, alpha=float(rng.uniform(0.55, 0.93)), beta=int(rng.integers(0, 42)))
    if rng.random() < 0.08:
        t = 255 - t
    return t


def example(groups, i, cal, rng):
    def one(group):
        values = groups[group, cal]
        return values[int(rng.integers(0, len(values)))]

    def member():
        return sign.ORDER[int(rng.choice(4, p=(0.29, 0.29, 0.29, 0.13)))]

    typ = i % 16
    v = bool(rng.integers(0, 2))
    y = 0
    positions = ()
    if typ == 0:
        kind = "single"
        plane = one(member())
    elif typ == 1:
        kind = "prose"
        plane = crop_negative(*one("books"), rng)
    elif typ < 4:
        kind = "page"
        plane, aspect = one("print")
        w = int(round(90 * np.exp(np.clip(aspect, -3, 3) / 2)))
        h = int(round(90 * np.exp(-np.clip(aspect, -3, 3) / 2)))
        plane = cv2.resize(plane, (w, h))
        if v:
            plane = plane.T
    elif typ in (4, 5):
        kind = "scan"
        plane, v, box = one("strips")
        j = int(v)
        n = len(box)
        y = vision.label(n, v)
        positions = [(a[j + 2] + b[j]) / (2 * plane.shape[1 - j]) for a, b in zip(box, box[1:])]
    else:
        kind = str(rng.choice(["equal", "square", "loose", "crowded"], p=[0.16, 0.12, 0.46, 0.26]))
        n = 2 if kind == "square" or rng.random() < 0.22 else int(rng.integers(3, 9))
        c = member()
        candidates = [one(c if rng.random() < 0.88 else member()) for _ in range(n)]
        plane, positions = assemble(candidates, v, rng, kind)
        y = vision.label(n, v)
    # Blur and scale the paper, while retaining fractional image boundaries.
    photo = photometry(plane, rng)
    images, ratio = vision.preview(photo)
    return kind, images, ratio, y, positions


def generate(groups, folder, mode, n):
    stats = Counter()
    cal = int(mode == "cal")
    rng = np.random.Generator(np.random.PCG64(SEED + 150 + cal))
    labels = np.zeros(n, dtype="<i4")
    ratios = np.empty(n, dtype="<f4")
    positions = np.zeros((n, 7), dtype="<f4")
    with (folder / (mode + ".u8")).open("xb") as f:
        for i in range(n):
            name, x, r, t, p = example(groups, i, cal, rng)
            f.write(x.tobytes())
            stats[name] += 1
            labels[i], ratios[i] = t, r
            positions[i, : len(p)] = p
            if t:
                assert all(0 < b < 1 and a < b for a, b in zip([0, *p], p, strict=False))
                assert len(p) + 1 == vision.decode(t)[0]
            if i % 16384 == 0:
                print(mode, i, flush=True)
    np.savez(folder / (mode + ".npz"), labels=labels, ratios=ratios, targets=positions)
    assert int((labels == 0).sum()) == n // 4
    return dict(counts=stats, rows=n, classes=np.bincount(labels, minlength=15).tolist())


def main(pin):
    cg = cpu()
    start = perf_counter()
    init = bind(pin)
    if OUT.exists() or DIR.exists():
        raise FileExistsError("Examples already exist")
    groups, counts = load_sources()
    with TemporaryDirectory(dir=enrol.DIR) as t:
        path = Path(t) / "examples"
        path.mkdir()
        report = {m: generate(groups, path, m, n) for m, n in SETS.items()}
        assert init == bind(pin)
        digests = {p.name: sha(p) for p in sorted(path.iterdir())}
        path.rename(DIR)
        write(
            OUT,
            dict(
                bindings=init, records=counts, composition=report, files=digests, cost=receipt(cg, start)
            ),
        )
        print(OUT, sha(OUT))


def verified(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("No authenticated training arrays")
    r = read(OUT)
    assert r["bindings"] == bind(SOURCES)
    for f, h in r["files"].items():
        if sha(DIR / f) != h:
            raise ValueError("Damaged " + f)
    return r


if __name__ == "__main__":
    main(*sys.argv[1:])
