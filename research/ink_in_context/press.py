"""Set a paragraph in type with drawing slots at scalar interval boundaries."""

from __future__ import annotations
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw
import regex
from research.follow_ink import paper
from .study import rank


def tight(ink):
    y, x = np.nonzero(ink)
    if not len(x):
        return None
    return tuple(map(int, (x.min(), y.min(), x.max() + 1, y.max() + 1)))


def chip(ink, box):
    x, y, u, v = box
    return ink[y:v, x:u]


def signature(ink):
    import hashlib

    rect = tight(ink)
    if rect is None:
        return None
    t = chip(ink, rect)
    return hashlib.sha256(
        np.asarray(t.shape, dtype="<i4").tobytes() + t.tobytes()
    ).hexdigest()


def png(im):
    buf = BytesIO()
    im.save(buf, format="PNG", compress_level=2)
    return buf.getvalue()


def stroke(image, side):
    """Preserve aspect and the intervening white spaces. Return foreground."""
    r = tight(image)
    if r is None:
        return None
    tile = Image.fromarray(chip(image, r))
    w, h = tile.size
    z = max(w, h)
    shape = (max(1, round(side * w / z)), max(1, round(side * h / z)))
    return np.array(tile.resize(shape, Image.Resampling.LANCZOS))


def overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def sites(doc, answers, count):
    """The answer order enters the teacher only. Choose other slots by document hash."""
    s = doc["page"]
    ends = {0, *(m.end() for m in paper.CLUSTER.finditer(s))}
    chosen = [tuple(pair[0]) for pair in answers]
    assert len(chosen) == 2 and not overlap(*chosen)
    if any(
        i not in ends or j not in ends or not (0 <= i < j <= len(s)) for i, j in chosen
    ):
        return None
    pool = []
    for m in regex.finditer(r"\p{Han}{1,3}|[\p{L}\p{M}&&\P{Han}]+|\p{N}+", s, regex.V1):
        i, j = m.span()
        if i in ends and j in ends and not any(overlap((i, j), v) for v in chosen):
            pool.append((i, j))
    pool.sort(key=lambda p: rank(doc["key"], "other", *p))
    k = count - 2
    if not 0 <= k <= len(pool):
        return None
    return chosen + pool[:k]


def compose(doc, spans, inks, school):
    """An upright, one-column print with replaceable slots. Return the actual slot rectangles."""
    assert len(spans) == len(inks)
    key, text = doc["key"], doc["page"]
    faces, width, _ = paper.style(doc["lang"], school, key)
    by_offset = {i: (j, k) for k, (i, j) in enumerate(spans)}
    skip = 0
    lines = []
    row = []
    used = 0
    for m in paper.CLUSTER.finditer(text):
        i = m.start()
        if i < skip:
            continue
        if i in by_offset:
            skip, k = by_offset[i]
            mark = inks[k]
            side = max(mark.shape)
            # Keep a fixed advance when two occupants of an evaluation page trade places.
            adv = side + 6
            atom = (adv, None, k)
        else:
            char = paper.letter(faces, m.group())
            if char is None:
                raise ValueError("A source grapheme is unavailable")
            atom = (char[3], char, None)
        if row and used + atom[0] > width:
            lines.append(row)
            row = []
            used = 0
        row.append(atom)
        used += atom[0]
    if row:
        lines.append(row)
    out = Image.new("L", (width + 52, 46 * len(lines) + 44), 255)
    canvas = ImageDraw.Draw(out)
    boxes = [None] * len(inks)
    for line, atoms in enumerate(lines):
        left = 26
        base = 55 + line * 46
        for advance, char, k in atoms:
            if k is None:
                canvas.text(
                    (left, base),
                    char[1],
                    font=paper.font(char[0])[0],
                    anchor="ls",
                    fill=21,
                )
            else:
                part = inks[k]
                h, w = part.shape
                x = left + (advance - w) // 2
                y = base - 11 - h // 2
                out.paste(Image.fromarray(255 - part), (x, y))
                boxes[k] = (x, y, x + w, y + h)
            left += advance
    pixels = 255 - np.asarray(out)
    for k, rect in enumerate(boxes):
        if not np.array_equal(chip(pixels, rect), inks[k]):
            raise ValueError("Printing changed a drawing")
    return out, boxes
