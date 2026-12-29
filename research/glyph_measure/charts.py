"""Optical teacher pictures at measured advances, without a linguistic target."""

from collections import Counter
from io import BytesIO
import sys
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
from research.ink_span import alphabet
from . import study as s
from .study import c, old


def paint(text, face, code):
    if len(text) != 1 or ord(text) not in code:
        return None
    width = round(face.getlength(text))
    if not 2 <= width <= 32:
        return None
    # The baseline is fixed across the line, including stops and punctuation.
    image = Image.new("L", (48, 48))
    ImageDraw.Draw(image).text((8, 33), text, anchor="ls", font=face, fill=255)
    r = image.getbbox()
    if r is None or r[1] < 8 or r[3] > 40:
        return None
    x = min(r[0], 8)
    end = max(r[2], width + 8)
    if end - x > 32:
        return None
    tile = np.zeros((32, 32), np.uint8)
    tile[:, : end - x] = np.asarray(image)[8:40, x:end]
    assert tile.sum() == np.asarray(image).sum() > 0
    return tile, end - x


def create(columns):
    words = alphabet.vocab()
    output = []
    sizes = []
    info = []
    for path, key in old.old.FONTS.items():
        target = c.check(old.old.FONT_ROOT / path, key)
        index = 2 if "noto" in path else 0
        with TTFont(target, fontNumber=index) as f:
            covered = set(f.getBestCmap())
        font = ImageFont.truetype(str(target), 24, index=index)
        pixels = np.zeros((7900, 32, 32), np.uint8)
        actual = np.zeros(7900, np.int16)
        counts = Counter()
        for i, variants in enumerate(columns):
            counts["requested"] += 1
            opt = paint(words[variants[0]], font, covered)
            if opt is not None:
                pixels[i], actual[i] = opt
                counts["painted"] += 1
                counts["short"] += int(actual[i] < 19)
        assert 0 < counts["painted"] <= 7900
        output.append(pixels)
        sizes.append(actual)
        info.append(dict(path=path, index=index, em=24, counts=counts))
    return np.stack(output), np.stack(sizes), info


def main(reserved):
    t, b = s.begin(
        "charts",
        s.path("reservation"),
        s.R / "charts.py",
        old.old.R / "alphabet.py",
        *s.COMMON,
    )
    assert s.read("reservation", reserved)["eligible"]
    course = s.course()
    _, meta = old.sources()
    digits = alphabet.columns(meta)
    assert len(digits) == 7900
    with np.load(old.asset(course, old.FACES), allow_pickle=False) as archive:
        atlas = {name: archive[name] for name in archive}
    charts, widths, info = create(digits)
    fallback = widths == 0
    charts[fallback] = np.broadcast_to(atlas["tiles"][0], charts.shape)[fallback]
    widths[fallback] = 32
    for name, value in (("tiles", charts), ("widths", widths)):
        atlas[name] = np.concatenate((atlas[name], value.astype(atlas[name].dtype)), 0)
    assert atlas["tiles"].shape == (9, 7900, 32, 32) and atlas["widths"].shape == (
        9,
        7900,
    )
    assert (atlas["tiles"].max((2, 3)) > 0).all()
    assert 2 <= atlas["widths"].min() and atlas["widths"].max() <= 32
    f = BytesIO()
    np.savez_compressed(f, **atlas)
    files = {s.FACES: c.install(s.W / s.FACES, lambda dst: dst.write(f.getvalue()))}
    with np.load(s.asset(dict(files=files), s.FACES), allow_pickle=False) as check:
        for name, value in atlas.items():
            assert np.array_equal(value, check[name])
    assert old.asset(course, old.ROWS).is_file()
    s.finish(
        "charts",
        t,
        b,
        reservation=reserved,
        course=s.COURSE,
        strips=course["strips"],
        faces=info,
        fonts=old.old.FONTS,
        original=meta["columns"],
        files=files,
        min_width=int(atlas["widths"].min()),
        count=int(len(fallback.ravel())),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
