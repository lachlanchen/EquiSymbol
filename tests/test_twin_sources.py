"""Synthetic sources only. No held request access."""

import pytest
from research.twin_print import pairs as p, draw
from PIL import ImageDraw, Image, ImageFont
import numpy as np


def test_both_layouts_preserve_all_words():
    passage = "小山上有杨树十八株。" * 11
    q = "树有几株？"
    a, b = [draw.page(passage, q, k) for k in draw.LAYOUTS]
    assert a.width == b.width == 1024 and a.height > b.height
    f = ImageFont.truetype(str(draw.FONT), 26, index=2)
    for ch in "小山十八树有几株？abc":
        x = Image.new("L", (32, 32), 255)
        d = ImageDraw.Draw(x)
        d.text(
            ((32 - d.textlength(ch, font=f)) / 2, 26), ch, fill=0, font=f, anchor="ls"
        )
        assert np.array_equal(
            np.asarray(draw.tile(ch, "fixed_cells")) < 128, np.asarray(x) < 128
        )
    with pytest.raises(ValueError):
        draw.page(passage * 70, q, draw.LAYOUTS[0])
    with pytest.raises(ValueError):
        draw.page("\u0378", q, draw.LAYOUTS[0])


def test_exact_recovery_and_ambiguous():
    q = "有几株？"
    orig = {"id": "q", "question": q, "answers": [{"answer_start": 7, "text": "十八"}]}
    row = {
        "start": 2,
        "passage": "小山上有树十八株。",
        "question": q,
        "sites": [96 * 5 + 1],
    }
    item = ("heading", "某处" + row["passage"] + "完", orig)
    assert p.trace(row, {q: [item]})[2] == dict(
        question=q, offset=7, source="q", answer="十八"
    )
    with pytest.raises(ValueError, match="ambiguous"):
        p.trace(row, {q: [item, item]})
    with pytest.raises(ValueError, match="missing"):
        p.trace(dict(row, start=0), {q: [item]})


def test_uniqueness_and_leak():
    a = dict(question="几个字", answer="甲甲", offset=0)
    b = dict(question="地名", answer="乙", offset=2)
    p.clean("甲甲乙", a, b)
    with pytest.raises(ValueError, match="repeated_answer"):
        p.clean("甲甲甲乙", a, dict(b, offset=3))
    with pytest.raises(ValueError, match="answer_in_question"):
        p.clean("甲甲乙", a, dict(b, question="甲甲在哪里"))
    with pytest.raises(ValueError, match="intersecting"):
        p.clean("甲甲乙", a, dict(b, answer="甲乙", offset=1))


def test_splits_cannot_share_titles_or_windows():
    rows = [
        dict(
            id=f"{i:03d}",
            article=f"{i:03d}",
            passage=str(i) + "甲" * 47 + "乙" + str(i),
            examples=[dict(question=f"word{i}")],
        )
        for i in range(97)
    ]
    rows.extend(
        [
            dict(rows[96], id="xx"),
            dict(
                id="yy", article="101", passage="丙", examples=[dict(question="word1")]
            ),
            dict(
                id="zz",
                article="105",
                passage="丁",
                examples=[dict(question="word105")],
            ),
        ]
    )
    test, train, count, _ = p.reserve(rows, set())
    assert len(test) == 96 and len(train) == 1 and train[0]["article"] == "105"
    assert (
        count["redundant_pair"] == count["shared_48"] == count["reserved_question"] == 1
    )
