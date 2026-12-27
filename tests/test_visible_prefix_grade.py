import numpy as np
from PIL import Image

from radial.stream_folio import Glyph
from research.visible_prefix import result as g, recount as r


def test_pixel_threshold():
    rgba = np.random.default_rng(1200612).integers(
        0, 256, (420, 600, 4), dtype=np.uint8
    )
    for a in (None, 255, 128, 0):
        if a is not None:
            rgba[:, :, 3] = a
        glyph = Glyph.from_image(Image.fromarray(rgba))
        assert g.count(glyph) == r.dark(glyph)
    light = Glyph.from_image(Image.new("RGB", (29, 17), "white"))
    dark = Glyph.from_image(Image.new("L", (29, 17), 127))
    middle = Glyph.from_image(Image.new("L", (29, 17), 128))
    assert g.direction([dark, light]) == ("left", [493, 0], 1.0)
    assert g.direction([light, middle])[0] == "tie"
    assert g.direction([light, light])[0] == "neither"
    assert g.direction([middle, dark])[0] == "right"


def test_direction():
    for txt, lang, expected in [
        ("Left. It is denser", "en", "left"),
        ("RIGHT", "en", "right"),
        ("rightmost", "en", None),
        ("Neither.", "en", None),
        ("Neither", "en", "neither"),
        (None, "zh", None),
        ("无。", "zh", None),
        ("无", "zh", "neither"),
        (" 左边", "zh", "left"),
    ]:
        assert g.literal(lang, txt) == r.first(txt, lang) == expected


def test_profiles():
    rows = []
    for i in range(64):
        turns = []
        for j, lang in enumerate(g.LANGUAGES):
            truth = "left" if i % 2 else "right"
            if not i % 4:
                truth = None
            flags = {k: bool((i + j) % i0) for i0, k in enumerate(g.METHODS, 2)}
            flags["short"] = bool(truth) and flags["short"]
            flags["published"] = flags["short"]
            views = {}
            for side in g.VIEWS:
                direction = truth if side == "forward" else g.reverse(truth)
                yes = i % 5 > 0
                pred = direction if yes else g.reverse(direction)
                closed = bool(truth)
                vote = "complete" if closed else "missing"
                views[side] = dict(
                    closed=closed,
                    word=pred,
                    right=closed and pred == direction,
                    right_original=closed and pred == truth,
                    vote=vote,
                    whole=closed and yes and flags["short"],
                )
            turns.append(
                dict(
                    lang=lang,
                    selected=True,
                    choice=flags,
                    truth=truth,
                    areas=[],
                    gap=0.2,
                    views=views,
                )
            )
        rows.append(dict(id=i, book=g.BOOKS[i % 2], turns=turns))
    result = g.report(rows)
    assert result["direction"]["zh"]["n"] == 48
    assert r.check_report(rows, result) == 6
    assert result["dependence_pass"]
