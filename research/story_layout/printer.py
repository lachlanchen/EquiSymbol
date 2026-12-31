"""Preserve line and tab advances during rasterization. No recognition or supplied boxes."""

from collections import Counter
from io import BytesIO
from PIL import Image, ImageDraw
from research.writing_hands import sheets

FACES = sheets.STYLES + ("basic",)
VIEWS = tuple(f + "_" + g for f in FACES for g in ("original", "flow"))


def compose(body, style, faithful):
    if style not in FACES or not body:
        raise ValueError("Expected a writing sample and known font")
    primary, letters = sheets.face(style)
    plain, regular = sheets.face("basic")
    x, y = 18, 36
    counts = Counter()
    layout = []
    for c in body:
        if c == "\n" and faithful:
            x = 18
            y += 37
            counts["line_breaks"] += 1
            continue
        tab = faithful and c == "\t"
        symbol = " " if c.isspace() else c
        if ord(symbol) in letters:
            current = primary
        elif ord(symbol) in regular:
            current = plain
            counts["fallback"] += 1
        else:
            current = plain
            symbol = "□"
            counts["missing"] += 1
        advance = max(1, round(current.getlength(symbol)))
        if tab:
            counts["tabs"] += 1
            advance = advance * 4 - (x - 18) % (advance * 4)
        if x + advance > 918:
            x = 18
            y += 37
            counts["wraps"] += 1
            if tab:
                advance = 4 * max(1, round(current.getlength(" ")))
        layout.append((x, y, symbol, current))
        x += advance
    if "".join(c for _, _, c, _ in layout if c != " ") != "".join(body.split()):
        raise ValueError("A nonspacing character was changed")
    return layout, y, counts


def paint(body, view):
    face, condition = view.split("_")
    assert view in VIEWS
    layout, last, counts = compose(body, face, condition == "original")
    im = Image.new("L", (936, last + 22), 255)
    draw = ImageDraw.Draw(im)
    for x, y, symbol, current in layout:
        draw.text((x, y), symbol, fill=0, font=current, anchor="ls")
    buf = BytesIO()
    im.save(buf, format="PNG")
    data = buf.getvalue()
    if condition == "flow":
        control, _ = sheets.paint(body, face)
        assert data == control
    return data, dict(height=im.height, visible=len("".join(body.split())), **counts)
