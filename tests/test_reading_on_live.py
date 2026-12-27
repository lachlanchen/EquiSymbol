from base64 import b64encode, b64decode
from io import BytesIO
import json
import http.client
import threading

from PIL import Image, ImageDraw
import numpy as np
import pytest
import torch
from equisymbol import leaf, united
from equisymbol.reading_on import live, lens, canvas as cv, model as m, server
from equisymbol.ink_span import answer as a
from equisymbol.visual_dialogue import print_run
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon, vocabulary
from radial.stream_folio import Glyph, Folio
from research.reading_on import origin


@pytest.fixture(scope="module")
def rig():
    torch.manual_seed(41)
    model = a.context.Reader(4, depth=2)
    model.directions.normal_(std=0.1)
    eye = torch.nn.ModuleDict(dict(eye=a.eye.Eye(4)))
    frozen = a.Model(eye, model).requires_grad_(False).eval()
    db = np.frombuffer(
        b"".join(sorted(origin.bitmap(t) for t in "山水火木")), np.uint8
    ).reshape(4, 128)
    room = cv.Room.make(frozen, db, np.arange(1, 5), torch.empty(0, 768))
    desk = leaf.Desk(united.Reader(frozen), dict(test=True))
    writer = m.Writer(5, "follow").eval()
    return live.Reader(desk, room, writer, dict(name="fixture"))


def original():
    page = Image.new("RGBA", (46, 39), (22, 222, 130, 45))
    p = ImageDraw.Draw(page)
    p.line((3, 1, 31, 23, 10, 31, 26, 37), fill=(130, 40, 60, 255), width=2)
    return Glyph.from_image(page)


def test_local_symbol_keeps_original(rig):
    picture = original()
    seq = Folio((picture, lens.paint("山"), picture))
    source = Carrier.make(lexicon(), seq)
    with torch.inference_mode():
        p, q = lens.fields(rig.room.reader, source.payload, "水")
        page = lens.Page.open(rig.room, p, q)
    assert len(page.local) == 1 and page.local[0] == picture
    novel = page.passage[0]
    record = dict(
        length=2,
        stop="eos",
        marks=[novel, page.passage[1]],
        trace=[
            (novel, 1, 3, 0.42, 0.31, 0.0, 1.0, 0.0),
            (page.passage[1], 2, 4, 0.83, 0.71, 0.07, 1.0, 0.73),
            (0, 0, -1, 0.9, 0.9, 0.9, 1.0, 0.0),
        ],
    )
    payload, raw, events, rects = live.visible(page, record)
    marks = Carrier.receive(lexicon(), payload).ink
    assert marks.cells == (picture, lens.paint("山"))
    with Image.open(BytesIO(raw)) as im:
        assert print_run.recover(im, [r["rect"] for r in events[:-1]]) == marks
    assert (
        events[0]["local"]
        and events[1]["op"] == "continue"
        and len(rects["source"]) == 2
    )
    record["trace"][1] = (page.passage[1], 2, 2, 0.4, 0.31, 0.03, 1.0, 0.5)
    with pytest.raises(ArithmeticError):
        live.visible(page, record)


def test_text_tape_native_tokens(rig):
    text = "山水火木一二十一。"
    ids = list(vocabulary().encode(text))
    p = lens.direct(text)
    assert p.ink == lens.direct(ids).ink
    assert b"".join(lens.packed(g) for g in p.ink.cells) == origin.paint(text)
    first = rig.read(text, "水", compose=True, limit=4)
    again = rig.read(
        first.files["source.eqg"], first.files["question.eqg"], compose=True, limit=4
    )
    native = rig.read(ids, "水", compose=True, limit=4)
    assert first.report["trace"] == again.report["trace"] == native.report["trace"]
    assert (
        first.files["answer.eqg"]
        == again.files["answer.eqg"]
        == native.files["answer.eqg"]
    )
    assert all(
        x["normalization"] == pytest.approx(1, abs=1e-5) for x in first.report["trace"]
    )
    assert first.report["length"] <= 4


def test_bad_fields_refused(rig):
    for phrase in (b"not a glyph", "\U0010ffff", " ", "山" * 509, [True]):
        with pytest.raises(ValueError):
            rig.read(phrase, "水", compose=True)
    with pytest.raises(ValueError):
        rig.read("水", "山" * 129, compose=True)
    with pytest.raises(ValueError):
        rig.read("水", "山", ["火", "木"], compose=True)


def test_origin_and_binary_bindings(rig):
    form = dict(
        compose=True,
        passage=dict(kind="text", value="山水"),
        ask=dict(
            kind="glyphs",
            value=b64encode(
                Carrier.make(lexicon(), lens.direct("水").ink).payload
            ).decode(),
        ),
    )
    with server.Application(rig, 0) as live_site:
        handler = threading.Thread(target=live_site.serve_forever, daemon=True)
        handler.start()
        try:

            def call(origin):
                conn = http.client.HTTPConnection(live_site.host, timeout=20)
                conn.request(
                    "POST",
                    "/read",
                    json.dumps(form),
                    headers={"Content-Type": "application/json", "Origin": origin},
                )
                res = conn.getresponse()
                msg = json.loads(res.read())
                conn.close()
                return res.status, msg

            assert call("https://example.org")[0] == 403
            code, message = call("http://" + live_site.host)
            assert code == 200
            items = message["files"]
            assert json.loads(b64decode(items["reading.json"])) == message["report"]
            assert message["report"]["task"] == "compose"
        finally:
            live_site.shutdown()
            handler.join()
