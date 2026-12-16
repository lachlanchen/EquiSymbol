"""Document integrity and symmetric exclusion on small examples."""

import pytest
import numpy as np
from research.folded_writing import news


def record(inside, language="zh"):
    return f'<doc origlang="{language}" docid="a">\n{inside}\n</doc>\n'.encode()


def test_reader():
    block = record('<seg id="1"> &lt;x&gt; &amp;lt; A&B </seg>')
    assert news.markup(block, "zh") == ([("a", 1, "<x> &lt; A&B")], 1)
    with pytest.raises(ValueError):
        news.markup(block + b"<junk>", "zh")
    with pytest.raises(ValueError):
        news.markup(block + block, "zh")
    with pytest.raises(ValueError):
        news.markup(block, "en")
    with pytest.raises(ValueError):
        news.markup(record('<seg id="2">a</seg>'), "zh")


def test_cross_direction_and_training():
    rows = [
        dict(en=a, zh=b, source=c, doc=d)
        for a, b, c, d in [
            ("a", "甲", "zh", "a"),
            ("b", "乙", "zh", "a"),
            ("c", "乙", "en", "b"),
            ("e", "丁", "en", "c"),
            ("u", "戊", "zh", "d"),
            ("e", "己", "en", "e"),
            ("z", "庚", "en", "f"),
        ]
    ]
    seen = np.array(
        [
            [True, False],
            [False, False],
            [False, False],
            [False, False],
            [False, True],
            [False, False],
            [False, False],
        ]
    )
    selected, counts = news.keep(rows, seen, {news.norm("庚")})
    assert selected == [rows[1], rows[3]]
    assert counts["zh"]["overlap"] == 2
    assert counts["en"]["duplicate"] == 3
    assert counts["en"]["documents"] == 1
    with pytest.raises(ValueError):
        news.keep(rows, seen[:-1], set())
