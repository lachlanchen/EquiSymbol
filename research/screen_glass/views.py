"""Twelve renderings per class. The new face in the screenshot study is absent."""

from collections import Counter
from time import monotonic
from fontTools.ttLib import TTFont
from PIL import Image, ImageFont, ImageDraw
import numpy as np
import sys
from research.ink_span import alphabet
from . import study as g
from .study import s, c

SIZES = (15, 19, 23, 27)


def raster(font, ch, amplitude):
    # Common imaginary em square. Retain the baseline of punctuation and Latin
    # characters, rather than centring each mark in isolation.
    width = round(font.getlength(ch))
    if width < 1:
        return None
    frame = Image.new("L", (width, amplitude), 0)
    ImageDraw.Draw(frame).text(
        (0, round(0.87 * amplitude)), ch, fill=255, font=font, anchor="ls"
    )
    if frame.getextrema()[1] <= 64:
        return None
    target = round(width * 24 / amplitude)
    if target > 32:
        return None
    target = max(4, target)
    scaled = frame.resize((target, 24), Image.Resampling.LANCZOS)
    result = np.zeros((32, 32), np.uint8)
    result[4:28, :target] = np.asarray(scaled)
    return result, target


def views(basis, labels):
    assert len(s.FONTS) == 3
    for face, path in enumerate(s.FONTS):
        index = 0 if face == 2 else 2
        full = s.FONT_ROOT / path
        with TTFont(full, fontNumber=index) as font:
            supported = font.getBestCmap()
        for size in SIZES:
            use = ImageFont.truetype(str(full), size, index=index)
            canvas = basis["tiles"][1].copy()
            widths = basis["widths"][1].copy()
            stats = Counter()
            t = monotonic()
            for j, ch in enumerate(labels):
                if ord(ch) not in supported:
                    stats["not_in_font"] += 1
                    continue
                mark = raster(use, ch, size)
                if mark is None:
                    stats["dimensions"] += 1
                    continue
                canvas[j], widths[j] = mark
                stats["new"] += 1
            assert (
                widths.min() >= 4
                and widths.max() <= 32
                and np.all(canvas.max((1, 2)) > 0)
            )
            assert stats["new"] > len(labels) / 2
            yield (
                canvas,
                widths,
                dict(path=path, size=size, seconds=monotonic() - t, count=stats),
            )


def main(pin):
    t, b = g.begin("views", g.R / "views.py", s.R / "alphabet.py", s.file("alphabet"))
    b.update(s.fonts())
    meta = s.load("alphabet", pin)
    words = alphabet.vocab()
    labels = [words[group[0]] for group in alphabet.columns(meta)]
    with np.load(c.check(s.ALPHABET, meta["shapes"]), allow_pickle=False) as z:
        original = {k: z[k] for k in z.files}
    items = []
    units = []
    summary = []
    for img, width, record in views(original, labels):
        print("appearance", len(items), record, flush=True)
        items.append(img)
        units.append(width)
        summary.append(record)
    data = dict(
        tiles=np.stack(items),
        widths=np.stack(units),
        tags=original["tags"],
        extras=original["extras"],
    )
    assert len(items) == 12
    file = g.W / "views.npz"
    weight = c.install(file, lambda stream: np.savez(stream, **data))
    with np.load(file, allow_pickle=False) as z:
        assert all(np.array_equal(data[k], z[k]) for k in data)
    g.publish(
        "views", t, b, alphabet=pin, columns=meta["n"], renderer=summary, state=weight
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
