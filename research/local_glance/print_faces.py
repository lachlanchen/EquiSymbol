"""Render the transfer stories, keeping the passage, wraps, tabs and line endings."""

from collections import Counter
from functools import lru_cache
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont
from research.writing_hands import sheets
from research.story_layout import reserve
from .fonts import FONTS


@lru_cache(maxsize=2)
def face(name):
    path = FONTS[name]
    with TTFont(path) as ft:
        keys = set(ft.getBestCmap())
    return ImageFont.truetype(str(path), 24, layout_engine=ImageFont.Layout.BASIC), keys


def compose(body, style, lines):
    primary, letters = face(style)
    plain, regular = sheets.face("basic")
    layout = []
    counts = Counter()
    x, y = 18, 36
    for c in body:
        if lines and c == "\n":
            x = 18
            y += 37
            layout.append(None)
            continue
        char = " " if c.isspace() else c
        if ord(char) in letters:
            f = primary
        elif ord(char) in regular:
            f = plain
            counts["fallback"] += 1
        else:
            raise ValueError(f"Missing fallback for U+{ord(c):04X}")
        advance = max(1, round(f.getlength(char)))
        tab = lines and c == "\t"
        if tab:
            advance = 4 * advance - (x - 18) % (4 * advance)
        if x + advance > 918:
            x = 18
            y += 37
            if tab:
                advance = 4 * max(1, round(f.getlength(char)))
        layout.append((x, y, char, f))
        counts["cells"] += 1
        x += advance
    return layout, y, counts


def photo(body, name, lines, tally):
    layout, y, counts = compose(body, name, lines)
    im = Image.new("L", (936, y + 22), 255)
    surface = ImageDraw.Draw(im)
    for cell in layout:
        if cell is not None:
            x, y, ch, font = cell
            surface.text((x, y), ch, fill=0, font=font, anchor="ls")
    frame = BytesIO()
    im.save(frame, format="PNG")
    if tally is not None:
        tally.update(counts)
    return frame.getvalue()


def centres(body, style):
    positions = []
    for cell in compose(body, style, True)[0]:
        if cell is None:
            positions.append((0, 0))
        else:
            x, y, ch, font = cell
            i, j, k, v = font.getbbox(ch, anchor="ls")
            positions.append((x + (i + k) / 2, y + (j + v) / 2))
    assert len(positions) == len(body)
    return dict(boxes=positions)


def extra(pin, stats):
    rows = reserve.inputs(reserve.s.read("source", pin))
    assert len(rows) == 226
    for i, v in enumerate(rows):
        for name in FONTS:
            tally = stats.setdefault(name, Counter())
            sheet = photo(v["passage"], name, True, tally)
            qs = [photo(q, name, False, tally) for q in v["questions"]]
            yield "transfer", False, i, (v, name + "_original", "stream", sheet, qs)
