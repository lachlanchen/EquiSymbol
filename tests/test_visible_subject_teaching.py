from io import BytesIO
from PIL import Image
import numpy as np
import pytest

from research.visible_subject import companions as c, teaching as h
from equisymbol.visual_dialogue import ink, spot_ink


def test_full_intensity():
    black = Image.new("L", (6, 3), 0)
    white = black.copy()
    white.putpixel((5, 2), 255)
    white.putpixel((3, 1), 2)
    stats, box, values = h.measures(black, white)
    assert values[2, 5] == 65025 and stats[0] == 65029 and box == [3, 1, 6, 3]
    assert stats == list(c.response(black, white))
    with pytest.raises(ValueError):
        h.measures(black, black)
    with pytest.raises(ValueError):
        h.measures(white, white.resize((3, 2)))


def test_two_questions_on_paper(tmp_path):
    output = []
    for i, lang in enumerate(("en", "zh")):
        frame = next(iter(next(iter(h.frames.pools(lang)))))
        words = list("天地")
        images = [
            ink.snapshot(frame.replace("@", w), serif=False, damage=6) for w in words
        ]
        r = dict(
            frame=frame,
            index=i,
            lang=lang,
            subjects=words,
            serif=False,
            damage=6,
            size=list(images[0].size),
            rgb=[ink.visual_hash(p) for p in images],
            moments=list(c.response(*images)),
        )
        result, pics, saved = h.trace(r)
        assert np.asarray(Image.open(BytesIO(saved))).sum() == r["moments"][0]
        for im in pics:
            output.append((r, spot_ink.sample(im).ravel(), result["centre"]))
        with pytest.raises(ValueError):
            h.trace(r | dict(serif=True))
        with pytest.raises(ValueError):
            h.trace(r | dict(moments=[0] * 3))
    fields = dict(
        offsets=np.cumsum([0] + [v.size for r, v, xy in output]),
        raw=np.concatenate([v for r, v, xy in output]),
        centres=np.asarray([xy for r, v, xy in output], np.float32),
    )
    cards = h.examples(tmp_path, [output[0][0], output[2][0]], fields)
    assert sum(len(a["files"]) for a in cards) == 6
    fields["raw"][-1] ^= 1
    with pytest.raises(AssertionError):
        h.examples(tmp_path / "broken", [output[0][0], output[2][0]], fields)
