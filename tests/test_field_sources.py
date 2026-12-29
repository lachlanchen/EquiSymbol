"""Synthetic publisher geometry and split checks for paired field reading."""

import numpy as np
from research.printed_fields import reserve as r


def span(s, bold=False, colour=0, left=0):
    return dict(
        font="Helvetica-Bold" if bold else "Times-Roman",
        color=colour,
        bbox=[left, 1, left + len(s) * 5, 10],
        chars=[
            dict(c=c, bbox=[left + 5 * i, 1, left + 5 * (i + 1), 10])
            for i, c in enumerate(s)
        ],
    )


def test_hidden_locator_is_not_supervision():
    title = span("xxxxx", True)
    box = dict(
        lines=[
            dict(
                spans=[
                    span("yyyyy", colour=0xFFFFFF),
                    title,
                    span(" [17] rest", left=25),
                ]
            )
        ]
    )
    assert r.ayto(box, "xxxxx", "17", (100, 100)) == dict(
        box=[0, 0.01, 0.25, 0.1], tag=[0.35, 0.01, 0.45, 0.1], code="17"
    )
    assert r.ayto(box, "xxxxx", "OE", (100, 100))["code"] is None
    assert r.ayto(box, "yyyyy", "17", (100, 100)) is None


def test_first_band():
    tile = np.full((100, 100), 255, np.uint8)
    tile[1, :] = 0
    tile[20:25, 10:30] = 0
    tile[40:50, 10:60] = 0
    assert r.band(tile, [0, 0.1, 0.8, 0.9]) == [0.09, 0.19, 0.31, 0.26]


def test_no_substitution_or_ambiguous_pair():
    rows = [
        dict(page=p, word=f"{p}/{j}", code=v)
        for p, codes in enumerate(
            [("13", "13"), ("12", "15"), ("16", "OE", None), ("12", "14")]
        )
        for j, v in enumerate(codes)
    ]
    a, n = r.choose("ayto", rows, {1}, {"3/1"}, 48)
    b, m = r.choose("ayto", rows[::-1], {1}, {"3/1"}, 48)
    assert a == b and n == m == 1 and {x["page"] for x in a} == {2}
    assert {x["code"] for x in a} == {"16", "OE"}


def test_question_views():
    for prompt in r.QUESTIONS:
        text = prompt.format("example")
        assert r.render(text, 0).mode == "RGB"
        assert r.render(text, 11).mode == "RGB"
