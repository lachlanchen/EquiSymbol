import io
from PIL import Image
from research.press_test import typeset as t, study as s
from research.press_test.reserve import grams, question, holds
from equisymbol.visual_dialogue import reading


def keep(raw, target, at, q="甲乙丙？", extra=()):
    return question(
        raw,
        dict(
            id=1,
            question=q,
            answers=[dict(text=w, answer_start=i) for w, i in [(target, at), *extra]],
        ),
        s.normalize,
        set(),
    )


def test_same_question_or_shared_alternative():
    sent = "甲乙丙丁和丙丁在甲岸。"
    x = keep(sent, "甲乙", 0)
    y = keep(sent, "丙丁", 2, q="第三個呢？")
    assert y["sites"] == [(2, 4), (5, 7)] and not y["unique"]
    assert holds(x, y)
    assert not holds(keep(sent, "甲乙", 0, extra=[("丙 丁", 5)]), y)
    assert not holds(keep(sent, "甲乙丙", 0), y)
    assert not holds(keep(sent, "甲", 0), y)
    assert not holds(x, keep(sent, "丙丁", 2))
    assert keep(sent, "甲乙", 2) is None


def test_normalized_interval_maps_to_whole_marks():
    sent = "ＡＢＣ、A B Ｃ"
    assert keep(sent, "ＡＢＣ", 0)["sites"] == [(0, 3), (4, 9)]
    assert len(set(grams("一" * 64))) == 1
    assert not list(grams("一" * 63))


def test_both_image_encodings_and_marks():
    source = "一二三文字ＡＢＣ、先後順序。" * 4
    media, areas = t.materials(source)
    tape = reading.opaque(media["glyphs"])
    assert len(tape) == len(source)
    with Image.open(io.BytesIO(media["grid"])) as page:
        for g, a in zip(tape.cells, areas["grid"], strict=True):
            assert (
                page.crop(a).convert("RGB").tobytes()
                == g.original().convert("RGB").tobytes()
            )
    for mode in ("grid", "serif", "jpeg"):
        with Image.open(io.BytesIO(media[mode])) as page:
            assert len(areas[mode]) == len(source)
            assert len({a[1] for a in areas[mode]}) > 1
            assert all(
                0 <= l < r <= page.width and 0 <= u < b <= page.height
                for l, u, r, b in areas[mode]
            )
            assert "exif" not in page.info
    assert not t.printable("\u000c")
