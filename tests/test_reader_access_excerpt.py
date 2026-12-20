from types import SimpleNamespace as Item

import pytest
from PIL import Image

from equisymbol.visual_dialogue import mark_range, mixed, reading, workspace
from equisymbol.visual_dialogue.response import Response
from radial.stream_folio import Glyph


def turn():
    custom = Glyph.from_image(Image.linear_gradient("L").crop((3, 4, 50, 27)))
    q = mixed.splice("A", custom, "C")
    p = reading.take("庭前")
    obj = Item(
        question=q,
        page=p,
        glyphs=Item(ink=p.glyphs),
        optics={"question": Item(cuts=q, marks=None)},
        result=Item(answer=Item(raw=q.glyphs)),
    )
    return obj, custom


def test_range_roundtrip_anonymous_pixels():
    t, p = turn()
    reply = Response(t, {}, {})
    assert reply.take(0, 1).spelling() == "庭"
    asked = reply.take(1, 2, field="question")
    assert asked.spelling() is None
    assert mixed.splice("a", asked).glyphs.cells[1] == p
    assert reply.take(0, 2, field="page") == t.page
    assert reply.take(0, 3, field="decisions") == t.question
    assert reply.take(1, 2, field="question-crops") == asked


def test_inserting_uses_the_original_rectangles():
    t, p = turn()
    chat = Item(state={}, last=t, token="foo", revision=1)
    msg = dict(tab=chat.token, revision=1, op="thumbnails")
    report = mark_range.request(chat, msg)
    assert report["streams"]["answer"] == 2
    assert "question-proposed" not in report["streams"]
    req = dict(msg, field="question", start=1, stop=2)
    view = mark_range.request(chat, req)
    assert len(view["tiles"]) == 1
    raw = mark_range.request(chat, dict(req, op="excerpt"))
    assert raw["preview"] != raw["input"]["value"]
    assert reading.opaque(workspace.decoded(raw["input"]["value"])).cells == (p,)
    for invalid in (
        dict(stop=1),
        dict(start=-1),
        dict(start=True),
        dict(field="unknown"),
        dict(revision=True),
        dict(revision=0),
        dict(stop=4),
    ):
        with pytest.raises(ValueError):
            mark_range.request(chat, req | invalid)
