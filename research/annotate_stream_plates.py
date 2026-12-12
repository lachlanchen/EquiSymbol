"""Private source-label tool. Nothing in this program runs inside the model.

All template locations and edits apply only to the annotation task. Development
and test references are reviewed on page renderings before fitting. The deployed
network receives no proposals or book metadata.
"""

from __future__ import annotations

import argparse
from collections import Counter
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

from research.stream_plate_sources import PRIVATE, BOOKS, reservation, acquire, read, write

PIN = "5232911b46dc0a1a391eeef2be99d3bbfe2329f12c6256a1247de83132296632"
WORK = PRIVATE / "annotations"
OUT = WORK / "pages"
NAMES = ("column", "strip", "head", "box")


def extents(values, pad=1):
    v = np.asarray(values).astype(np.int32).reshape(-1, 4)
    return [int(v[:, j].min()) - pad if j < 2 else int(v[:, j].max()) + pad for j in range(4)]


def rectangles(binary, area=4):
    n, _, stats, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(binary, dtype="u1"))
    if n <= 1:
        return np.zeros((0, 4), "i4")
    boxes = stats[(stats[:, 4] >= area) & (np.arange(n) != 0), :4].copy()
    boxes[:, 2:] += boxes[:, :2]
    return boxes


def tight(g, roi, minimum=5):
    x, y, u, v = map(round, roi)
    if u <= x or v <= y or x < 0 or y < 0 or u > g.shape[1] or v > g.shape[0]:
        raise ValueError("Bad annotation window " + str(roi))
    boxes = rectangles(g[y:v, x:u] < 186, area=minimum)
    if not len(boxes):
        return None
    a, b, c, d = extents(boxes, 0)
    return [x + a, y + b, x + c, y + d]


def tag(roi, kind, **notes):
    return dict(box=list(map(int, roi)), kind=kind, **notes)


def peak(a, low, high):
    return low + int(np.argmax(a[low:high]))


def column(g):
    h, w = g.shape
    bz = g < 196
    profile = bz.sum(1)
    t, b = (
        (peak(profile, 110, 280), peak(profile, 1310, 1460))
        if h > 1500
        else (peak(profile, 32, 148), peak(profile, 1180, 1320))
    )
    if not 1105 < b - t < 1220:
        return []
    xs = np.arange(891, 1023)
    borders = []
    for start in np.linspace(t + 3, b - 154, 8).astype(int):
        profile = bz[start : start + 150].mean(0)
        broad = np.maximum.reduce([np.roll(profile, j) for j in (-3, -2, -1, 0, 1, 2, 3)])
        score = profile[xs] + broad[xs - 55] + broad[xs - 248]
        borders.append(float(xs[score.argmax()]))
    # Page skew may move the outer ruling across ten or more pixels.
    slope, intercept = np.polyfit(np.arange(8), borders, 1)
    right = [round(intercept + slope * j) for j in range(8)]
    result = []
    # Mid-cell white seams keep the bottom strokes of tall forms.
    cuts = []
    for j in range(9):
        m = right[min(j, 7)] - 152
        a = round(t + (b - t) * j / 8)
        if j in (0, 8):
            edge = bz[a - 10 : a + 11, m - 74 : m + 74].sum(1)
            a += int(edge.argmax()) - 10
            cuts.append(a + (5 if j == 0 else -4))
        else:
            edge = bz[a - 21 : a + 22, m - 81 : m + 81].sum(1)
            a += (
                int(np.argmin(np.convolve(edge, [1, 2, 1], "same") + 0.1 * abs(np.arange(-21, 22)))) - 21
            )
            cuts.append(a)
    for j, r in enumerate(right):
        m = r - 152
        raw = tight(g, (m - 88, cuts[j], m + 88, cuts[j + 1]), 11)
        if raw is None:
            continue
        x, y, u, v = raw
        if v - y < 37 and (u - x < 74 or v - y < 32):
            continue
        result.append(tag(raw, "column", slot=j))
    return result


def strip(g):
    """Isolated rows of circled numbers below the drawings."""
    h, w = g.shape
    binary = g < 189
    candidates = []
    for x, y, u, v in rectangles(binary, area=20):
        if not (
            13 <= u - x <= 26
            and 13 <= v - y <= 27
            and 0.70 < (v - y) / (u - x) < 1.35
            and 70 <= x <= 1000
            and y >= 150
        ):
            continue
        a, b = (x + u) // 2, (y + v) // 2
        # White margins around printed captions.
        patch = binary[b - 15 : b + 15, a - 28 : a + 28]
        if patch.shape != (30, 56) or patch[:, :14].sum() + patch[:, -14:].sum() >= 16:
            continue
        candidates.append((int(a), int(b)))
    groups = []
    available = set(candidates)
    while available:
        x, y = min(available, key=lambda t: (t[1], t[0]))
        line = sorted(i for i in available if abs(i[1] - y) <= 8)
        available.difference_update(line)
        gaps = np.diff([i[0] for i in line])
        if len(line) >= 2 and np.median(gaps) > 67:
            groups.append(line)
    result = []
    for line in groups:
        for i, (a, b) in enumerate(line):
            ry = min(93, b - 1)
            top = b - ry
            base = b - 16
            left = max(a - 54, (line[i - 1][0] + a) // 2 if i else 0)
            right = min(a + 54, (line[i + 1][0] + a) // 2 if i + 1 < len(line) else w)
            if binary[base - 36 : base, a - 26 : a + 26].sum() < 16:
                continue
            rows = binary[top:base, left:right].sum(1)
            blanks = np.flatnonzero((rows[:-40] <= 1) & (rows[1:-39] <= 1))
            if len(blanks):
                top += int(blanks[-1]) + 1
            raw = tight(g, (left, top, right, base), 5)
            if raw is not None and max(raw[2] - raw[0], raw[3] - raw[1]) > 24:
                result.append(tag(raw, "strip", at=[a, b]))
    return result


def boxes(g):
    # Matched rules for drawing reference boxes on this one edition only.
    # Style, box dimensions and locations are not inputs at deployment.
    ink = np.maximum(0, (224.0 - g.astype("f4")) / 224.0)
    p = cv2.boxFilter(ink, -1, (78, 1))
    q = cv2.boxFilter(ink, -1, (1, 101))
    p = cv2.dilate(p, np.ones((4, 1), "u1"))
    q = cv2.dilate(q, np.ones((1, 4), "u1"))
    ct, cb = np.roll(p, 56, 0), np.roll(p, -56, 0)
    cl, cr = np.roll(q, 43, 1), np.roll(q, -43, 1)
    head, alt = np.roll(p, 30, 0), np.roll(p, -29, 0)
    # The printed whitespace on all four sides survives broken frame ink.
    across = cv2.boxFilter(ink, -1, (81, 6))
    down = cv2.boxFilter(ink, -1, (5, 111))
    void = (
        np.roll(across, 62, 0) + np.roll(across, -62, 0) + np.roll(down, 49, 1) + np.roll(down, -49, 1)
    )
    score = ct + cb + cl + cr + 0.5 * np.maximum(head, alt) - 4.0 * void
    # The gutter between the two columns gives a stable ruler even on
    # the pages with broken and almost invisible frame boundaries.
    ys = np.arange(180, 1420, 110)
    xs = [int(np.argmax(ink[y - 65 : y + 66, 480:660].sum(0))) + 480 for y in ys]
    slope, intercept = np.polyfit(ys, xs, 1)
    rows = np.arange(g.shape[0])
    cols = np.rint(rows * slope + intercept).astype(int)
    picked = []
    for shift in (-382, 76):
        levels = []
        for slot in range(4):
            x = cols + shift + 98 * slot
            scored = np.stack([score[rows, x + d] - 0.027 * abs(d) for d in range(-5, 6)])
            positions = np.argmax(scored, axis=0)
            values = scored[positions, rows]
            levels.append((values, x + positions - 5))
        means = np.stack([cv2.dilate(v, np.ones((7, 1), "u1")).ravel() for v, x in levels])
        line = 0.75 * means[0] + 0.55 * np.maximum(0, means - 0.54).sum(0)
        top = cv2.dilate(line, np.ones((133, 1), "u1")).ravel()
        for y0 in sorted(np.where((line == top) & (line > 0.67))[0], key=lambda t: -line[t]):
            if not 165 <= y0 < 1510 or means[0, y0] < 0.49:
                continue
            left = int(levels[0][1][y0])
            if any(abs(k["at"][0] - left) < 48 and abs(k["at"][1] - y0) < 135 for k in picked):
                continue
            if means[0, y0] < 1.15 and float(np.max(means[1:, y0])) < 0.76:
                continue
            for slot, (values, xs) in enumerate(levels):
                # Fit the additional boxes only within the same printed row.
                expected = y0 - slot * 98 * slope
                ys = np.arange(round(expected) - 6, round(expected) + 7)
                y = int(ys[np.argmax(values[ys] - 0.045 * abs(ys - expected))])
                x = int(xs[y])
                quality = float(values[y])
                if quality < 0.21 or void[y, x] > 0.17 or max(down[y, x - 49], down[y, x + 49]) > 0.08:
                    break
                # Mean ink in slot heading vs caption, excluding frame.
                # The pinyin band ends in a rule, while the caption
                # on an alternative drawing sits below a rule.
                hs = float(p[y - 33 : y - 25, x].max())
                aux = float(p[y + 26 : y + 35, x].max())
                above = float(ink[y - 53 : y - 32, x - 39 : x + 40].mean())
                below = float(ink[y + 33 : y + 54, x - 39 : x + 40].mean())
                prob = (hs - aux) + (below - above) * 2.5
                k = (
                    "head"
                    if (slot == 0 and (hs > 0.32 or prob > 0.07) or (hs > 0.51 and prob > 0.12))
                    else "box"
                )
                a, b = y - 26 if k == "head" else y - 54, y + 54 if k == "head" else y + 27
                r = tight(g, (x - 41, a, x + 42, b), 5)
                if r is None or max(r[3] - r[1], r[2] - r[0]) < 18:
                    break
                picked.append(tag(r, k, at=[x, y], fit=round(quality, 3), line=int(y0)))
    return sorted(picked, key=lambda z: ((z["at"][0] > 563), round(z["at"][1] / 14), z["at"][0]))


def propose(row, image):
    g = np.asarray(image)
    book = row["book"]
    fn = column if book in BOOKS[:2] else strip if book == BOOKS[2] else boxes
    hits = fn(g)
    return dict(page=row["id"], png=row["png"], size=row["size"], hits=hits)


def all_sources():
    return reservation(PIN)["rows"]


def file(row):
    return WORK / (row["part"] + "-" + str(row["ordinal"]) + ".json")


def reviewed(row):
    return WORK / (row["part"] + "-" + str(row["ordinal"]) + "-checked.json")


def propose_set(part, books):
    source = all_sources()[part]
    numbers = Counter()
    counts = Counter()
    for row in source:
        if row["book"] not in books:
            continue
        f = file(row)
        if reviewed(row).exists() or f.exists():
            raise FileExistsError(f)
        rec = propose(row, acquire(row))
        n = len(rec["hits"])
        counts[row["book"]] += n
        numbers[n] += 1
        write(f, rec)
    print(part, dict(counts), dict(sorted(numbers.items())))


def marked(img, hits, labels=True, detail=False):
    im = img.convert("RGB")
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    for j, r in enumerate(hits):
        x, y, u, v = r["box"]
        tint = {"column": "#c7141c", "strip": "#177804", "head": "#0d58f6", "box": "#d90e51"}[r["kind"]]
        draw.rectangle((x - 2, y - 2, u + 1, v + 1), outline=tint, width=2)
        if labels:
            draw.text((x + 1, y - 2), str(j), font=font, anchor="lb", fill=tint)
    return im


def plot(part, indices, width, cols=3, mode="page"):
    source = all_sources()[part]
    panel = []
    OUT.mkdir(parents=True, exist_ok=True)
    for i in indices:
        row = source[i]
        ann = read(reviewed(row) if reviewed(row).exists() else file(row))
        img = acquire(row)
        if ann["page"] != row["id"] or ann["png"] != row["png"]:
            raise ValueError("Wrong overlay")
        im = marked(img, ann["hits"])
        if mode == "column":
            im = im.crop((602, 28, 1010, 1422))
        elif mode == "body":
            im = im.crop((74, 113, 1047, 1528))
        if mode == "raw":
            im = img.convert("RGB")
        scale = width / im.width
        pic = im.resize((width, round(im.height * scale)), Image.Resampling.LANCZOS)
        panel.append((f"{part[0]}{i}  p{row['page']}  n={len(ann['hits'])}", pic))
    h = max(p.height for _, p in panel) + 27
    chart = Image.new("RGB", ((width + 4) * cols, h * ((len(panel) + cols - 1) // cols)), "#e5e7e9")
    draw = ImageDraw.Draw(chart)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    for i, (name, pic) in enumerate(panel):
        x, y = (width + 4) * (i % cols), h * (i // cols)
        draw.text((x + 2, y + 3), name, fill="#002234", font=font)
        chart.paste(pic, (x, y + 22))
    chart.save(OUT / "review.png")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("fit", "dev", "test"))
    p.add_argument("books", nargs="+", choices=BOOKS)
    args = p.parse_args()
    propose_set(args.part, args.books)
