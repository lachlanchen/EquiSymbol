"""Properties of automatic reading order, rank isolation and packet fidelity."""

import json
from hashlib import sha256
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import pytest
from radial.stream_folio import Glyph, Folio
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol import (
    article,
    page_paragraphs as layout,
    paper_reader as paper,
    paper_packets as packets,
)


def sheet():
    frame = Image.new("L", (560, 510), 255)
    draw = ImageDraw.Draw(frame)
    for y in [6, 23]:
        draw.rectangle((50, y, 500, y + 9), fill=35)
    for y in [
        55,
        73,
        91,
        109,
        127,
        168,
        186,
        204,
        222,
        240,
        281,
        299,
        317,
        335,
        353,
        394,
        412,
        430,
    ]:
        for left in [48, 292]:
            for x in range(left, left + 218, 14):
                draw.rectangle((x, y, x + 10, y + 10), fill=0)
    draw.rectangle((8, 92, 14, 366), fill=12)
    return frame


def test_columns_with_title_and_margin():
    x = layout.locate(sheet())
    assert x == layout.locate(ImageOps.invert(sheet()))
    assert x[0].column == 0 and x[-1].box[2] < 22
    body = [i for i in x if i.column]
    assert {i.column for i in body} == {1, 2}
    assert all(
        i.box[0] > 14 and (i.box[2] < 285 if i.column == 1 else i.box[0] > 275)
        for i in body
    )
    assert [i.column for i in body] == sorted(i.column for i in body)
    assert sum(i.lines for i in body) == 36


def test_rows_and_blank():
    assert not layout.locate(Image.new("L", (600, 450), 255))
    assert layout._intervals(np.array([1, 0, 1, 1, 1, 0, 0, 1], bool), 1) == [
        (0, 5),
        (7, 8),
    ]
    for p in layout.locate(sheet()):
        a, b, x, y = p.box
        assert 0 <= a < x <= 560 and 0 <= b < y <= 510


def test_span_bound():
    text = " .a  zz   世界 \t" * 1280
    r = list(paper._spans(text))
    assert "".join(v for i, v in r) == text
    assert all(text[i : i + len(v)] == v and 1 <= len(v) <= 2048 for i, v in r)
    assert len(list(paper._spans("X" * 4096))) == 2


def test_ranges_and_channels():
    assert list(paper._within(2, 4, 4)) == [1, 2, 3]
    for v in [(1, 65, 65), (3, 2, 3), (0, 3, 3), (True, 3, 3), (1, 1.0, 3)]:
        with pytest.raises(ValueError):
            paper._within(*v)
    for x in [[], [-1], [None], [True]]:
        with pytest.raises(ValueError):
            paper.as_print(x)
    reader = paper.Reader(None, None)
    for x in [" ", "", "Y" * 257]:
        with pytest.raises(ValueError):
            reader.query(x)


def test_ink_ids_and_packet(tmp_path):
    reader = paper.Reader(None, None)
    paper1 = reader.open("Paper A\n\nPaper B and a second topic.")
    assert paper1.addresses[1].field == 2 and paper1.meta["lost"] == 0
    question = "Paper B"
    anonymous = article.capture(question).visual
    tape = Carrier.make(lexicon(), anonymous)
    ranks = [
        paper1.find(q, method="bm25")
        for q in (question, tape.payload, tape.ink, list(tape.addresses))
    ]
    assert all(x.ranked == ranks[0].ranked for x in ranks)
    assert ranks[0].ranked[0].field == 2
    out = packets.pack(ranks[0])
    out.save(tmp_path / "test")
    assert out.record["hits"][0]["reading"]["text"] == "Paper B and a second topic."
    assert out.record["reply"] is None
    for k, pin in out.record["hashes"].items():
        data = (tmp_path / "test" / k).read_bytes()
        assert sha256(data).hexdigest() == pin
        if k.endswith(".eqg"):
            assert Carrier.receive(lexicon(), data).corrections == 0
    assert (
        json.loads((tmp_path / "test/reading.json").read_text())["question"]["text"]
        == question
    )


def test_unencoded_survival():
    anonymous = Glyph(9, 7, bytes(range(252)))
    embedded = Folio((anonymous, *article.capture(" surface ").visual.cells))
    packet = Carrier.make(lexicon(), embedded)
    reader = paper.Reader(None, None)
    for source in (embedded, packet.payload):
        p = reader.open(source)
        response = packets.pack(p.find("surface"))
        assert response.record["hits"][0]["reading"]["text"] is None
        assert (
            Carrier.receive(lexicon(), response.files["result-1.eqg"]).ink == embedded
        )


def test_repeated_field_and_bad_inputs():
    reader = paper.Reader(None, None)
    page = reader.fields([(2, 0, "read"), (2, 4, "write"), (3, 0, "write")])
    out = page.find("write")
    assert [x.field for x in out.ranked].count(2) == 1
    assert len(out.summary()) == 2
    with pytest.raises(ValueError):
        page.find("hello", method="bogus")
    with pytest.raises(ValueError):
        reader.open(" ")
    with pytest.raises(ValueError):
        out.ask(False)
    with pytest.raises(ValueError):
        packets.pack(out, count=6)


def test_match_file_requires_digest(tmp_path):
    f = tmp_path / "model"
    f.write_bytes(b"broken")
    with pytest.raises(ValueError):
        article.decode(f, paper.MATCH, dual=False)


def test_cli_rejects_missing_questions(tmp_path):
    with pytest.raises(SystemExit):
        packets.arguments(["input.pdf", "--out", str(tmp_path / "answers")])
