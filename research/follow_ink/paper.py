"""Render whole paragraphs independently of questions. Map byte intervals to the actual merge grid."""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
import math
from pathlib import Path
import unicodedata

from fontTools.ttLib import TTFont
from PIL import ImageFont, Image, ImageDraw
import regex

ROOT = Path("/usr/share/fonts")
# The editorial choice of a set of faces is separate from checking its coverage.
FACES = (
    ("opentype/noto/NotoSansCJK-Regular.ttc", 2, 28),
    ("opentype/noto/NotoSerifCJK-Regular.ttc", 2, 28),
    ("truetype/dejavu/DejaVuSerif.ttf", 0, 27),
    ("truetype/arphic/ukai.ttc", 0, 31),
)
CLUSTER = regex.compile(r"\X")


@lru_cache(maxsize=4)
def font(index):
    name, part, size = FACES[index]
    face = ImageFont.truetype(
        str(ROOT / name), size, part, layout_engine=ImageFont.Layout.BASIC
    )
    with TTFont(ROOT / name, fontNumber=part, lazy=True) as tt:
        codes = frozenset(t for t, v in tt.getBestCmap().items() if v != ".notdef")
    return face, codes


@lru_cache(maxsize=65536)
def letter(faces, chars):
    if chars.isspace():
        return faces[0], " ", (0, -24, 10, 6), 10
    if any(unicodedata.category(c).startswith("C") for c in chars):
        return None
    for i in faces:
        face, codes = font(i)
        if any(ord(c) not in codes for c in chars):
            continue
        box = face.getbbox(chars, anchor="ls")
        if box is None or box[3] <= box[1] or box[2] <= box[0] or box[3] - box[1] > 51:
            continue
        return i, chars, box, max(1, round(face.getlength(chars)))
    return None


def style(lang, train, key):
    i = int(key[:8], 16)
    if train:
        primary = i % 2
        return (
            (primary, 1 - primary),
            (832, 928, 1024)[(i // 2) % 3],
            (0, 0, 1, -1)[(i // 6) % 4],
        )
    return ((3, 2) if lang == "zh" else (2, 3)), 960, (1, -1)[i % 2]


def supports(text, faces):
    return all(letter(faces, ch) is not None for ch in CLUSTER.findall(text))


@dataclass
class Sheet:
    image: Image.Image
    # One enclosing rectangle for each Unicode scalar. A multi-scalar
    # grapheme occupies one box and is counted once per scored byte piece.
    boxes: tuple


def rectangle(box, orig, out, theta):
    x, y, a, b = box
    if theta:
        ox, oy = orig[0] / 2, orig[1] / 2
        tx, ty = out[0] / 2, out[1] / 2
        c, s = math.cos(theta), math.sin(theta)
        pts = [
            (tx + c * (i - ox) + s * (j - oy), ty - s * (i - ox) + c * (j - oy))
            for i in (x, a)
            for j in (y, b)
        ]
        xx, yy = zip(*pts, strict=True)
        x, y, a, b = (
            math.floor(min(xx)),
            math.floor(min(yy)),
            math.ceil(max(xx)),
            math.ceil(max(yy)),
        )
    if not (0 <= x < a <= out[0] and 0 <= y < b <= out[1]):
        raise ArithmeticError("Character outside the printed page")
    return (x, y, a, b)


def draw(text, lang, train, key):
    faces, width, skew = style(lang, train, key)
    line = []
    lines = []
    x = gap = 0
    for group in CLUSTER.finditer(text):
        z = letter(faces, group.group())
        if z is None:
            raise ValueError("Unprintable cluster")
        n = z[3]
        if line and x + n > width:
            split = (
                gap
                if gap and sum(t[0][3] for t in line[gap:]) < width // 3
                else len(line)
            )
            lines.append(line[:split])
            line = line[split:]
            x = sum(t[0][3] for t in line)
            gap = 0
        line.append((z, group.end() - group.start()))
        x += n
        if z[1].isspace():
            gap = len(line)
    if line:
        lines.append(line)
    w = max(sum(t[0][3] for t in row) for row in lines)
    im = Image.new("RGB", (max(158, w + 52), max(96, 46 * len(lines) + 44)), "white")
    canvas = ImageDraw.Draw(im)
    boxes = []
    for row, line in enumerate(lines):
        x, y = 26, 55 + row * 46
        for (f, ch, (left, t, r, b), advance), count in line:
            canvas.text((x, y), ch, font=font(f)[0], fill="#171716", anchor="ls")
            boxes.extend([(x + left, y + t, x + r, y + b)] * count)
            x += advance
    orig = im.size
    angle = 0.62 * skew
    if angle:
        im = im.rotate(angle, Image.Resampling.BICUBIC, expand=True, fillcolor="white")
        buf = BytesIO()
        im.save(buf, "JPEG", quality=73)
        im = Image.open(BytesIO(buf.getvalue())).convert("RGB")
    if len(boxes) != len(text):
        raise ArithmeticError("Lost a source position")
    return Sheet(
        im, tuple(rectangle(q, orig, im.size, math.radians(angle)) for q in boxes)
    )


def pieces(text, parts):
    """Map lossless byte pieces to half-open character ranges, including both ends of a split scalar."""
    from bisect import bisect_left, bisect_right

    if not parts or any(not x for x in parts) or b"".join(parts) != text.encode():
        raise ValueError("Inconsistent visible spelling")
    breaks = [0]
    for ch in text:
        breaks.append(breaks[-1] + len(ch.encode()))
    seq = []
    x = 0
    for part in parts:
        y = x + len(part)
        seq.append((bisect_right(breaks, x) - 1, bisect_left(breaks, y)))
        x = y
    return seq


def weights(boxes, size, rows, cols):
    """Compute exact overlap areas in a common integer coordinate system."""
    from collections import Counter

    w, h = size
    mass = Counter()
    for left, t, r, b in set(boxes):
        if not (0 <= left < r <= w and 0 <= t < b <= h):
            raise ValueError("Invalid site")
        for y in range(t * rows // h, (b * rows - 1) // h + 1):
            dy = min((y + 1) * h, b * rows) - max(y * h, t * rows)
            for x in range(left * cols // w, (r * cols - 1) // w + 1):
                dx = min((x + 1) * w, r * cols) - max(x * w, left * cols)
                mass[y * cols + x] += dx * dy
    z = sum(mass.values())
    if not z:
        raise ValueError("Unmeasured piece")
    return [[i, mass[i] / z] for i in sorted(mass)]


def targets(sheet, grid, source, site, alphabet):
    t, h, w = grid
    a, b = site
    if (
        t != 1
        or h % 2
        or w % 2
        or not (0 <= a < b <= len(source))
        or len(source) != len(sheet.boxes)
    ):
        raise ValueError("Invalid target or merge grid")
    text = source[a:b]
    code = alphabet.encode(text)
    sites = pieces(text, [alphabet.words[j] for j in code])
    return code, [
        weights(sheet.boxes[a + i : a + j], sheet.image.size, h // 2, w // 2)
        for i, j in sites
    ]
