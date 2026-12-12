import numpy as np
import pytest
from PIL import Image

from radial.stream_folio import Glyph
from radial.stream_local_words import lexicon
from research.stream_mixed_cases import Span, echo, history, lookup, pairs, splice
from research.stream_mixed_material import inspect_one, language


@pytest.fixture(scope="module")
def joint():
    return language()


def paint(i):
    return Glyph.from_image(Image.new("RGBA", (12 + i, 10), color=(0, i, 1, 255)))


def check(joint, msg):
    c, j = joint
    enc = lexicon(c)
    a = msg.bind(enc)
    b = msg.bind(enc, handles=True)
    assert a.objects == b.objects
    inspect_one(j, msg, a, b, paint)


def test_grounded_queries(joint):
    for merged in (False, True):
        for zh in (0, 1):
            for q in (3, 5):
                item = lookup([(1, 2), (3, 4)], q, 1, zh, merged=merged)
                assert item.answer.pieces == (4,)
                check(joint, item)
            posts = history([(1, 3), (0, 8), (6, 11)], [6, 1], zh, merged=merged)
            assert posts.answer.pieces[1::3] == (11, 3)
            check(joint, posts)
            check(
                joint, echo("A real language has punctuation.", [2, 6, 2], zh, np.random.default_rng(40))
            )
            with pytest.raises(ValueError):
                history([(1, 3), (1, 8)], [1, 1], zh)


def test_question_information(joint):
    doc = "Blue contains sky. Two stones."
    spans = pairs(
        doc,
        [
            ("What colour?", "Blue"),
            ("What about blue?", "sky"),
            ("What count?", "Two"),
            ("What count?", "stones"),
            ("First?", "Blu"),
        ],
    )
    assert len(spans) == 2 and spans[1].row == 2
    for partial in (True, False):
        a, b = splice(doc, spans, [91, 8], partial, np.random.default_rng(18))
        assert a.page == b.page and a.answer != b.answer
        assert b.answer.pieces[1] == 8
        check(joint, a)
        check(joint, b)
    with pytest.raises(ValueError):
        splice(doc, spans, [3, 3], False, None)
    with pytest.raises(ValueError):
        splice(doc, [spans[0], Span("Also?", 0, 1, 5)], [3, 5], False, None)
