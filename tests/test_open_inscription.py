from base64 import b64encode
import json
import pytest
from PIL import Image
from equisymbol.visual_dialogue import open_forms as o
from research.open_inscription import choose as d


def test_archive():
    b = b"abc123"
    page = (
        b"test"
        + o.MARKER
        + json.dumps(dict(book=dict(art={o.digest(b): b64encode(b).decode()}))).encode()
        + b"</script>"
    )
    assert o.drawings(page) == {o.digest(b): b}
    for wrong in (
        page + page,
        page[:-2],
        page.replace(o.digest(b).encode(), b"changed"),
    ):
        with pytest.raises(ValueError):
            o.drawings(wrong)


def test_missing_text():
    row = dict(head="卜", slots={"oracle": 0})
    source = dict(
        head="卜",
        stage="oracle",
        sha256="drawing",
        png="ink",
        page="ref",
        file="title",
        license="Public domain",
        copyrighted="False",
    )
    assert o.entry(row, [source]).sections[0]["facts"] == {}
    with pytest.raises(ValueError):
        o.entry(row, [dict(source, head="水")])


def test_question_intervention():
    book = o.Atlas()
    assert len(book.entries) == 1628 and len(book.art) == 3476
    sample = d.matches(book, limit=2)
    assert len(sample) == 2
    for lang in d.PROMPTS:
        for view in d.VIEWS:
            pair = [d.photograph(name, rows, view, lang, 1) for name, rows in sample]
            assert d.match_size(pair)
            dx = Image.new("RGB", pair[0][0].size, "black")
            with pytest.raises(ValueError):
                d.match_size([pair[0], (dx, pair[1][1])])


def test_anonymous_alphabet():
    book = o.Atlas()
    assert book.lookup(" 水") is None and book.lookup("水", "alias") is None
    page = book.lookup("水")
    v, _ = o.volume.table(book, page)
    assert {"bronze", "oracle", "seal", "Mandarin"} <= {s.field for s in v.rows}
    image, boxes = v.render()
    for s, b in zip(v.rows, boxes, strict=True):
        assert s.ink == s.ink.anonymous()
        assert s.ink.original().convert("RGB").tobytes() == image.crop(b).tobytes()
