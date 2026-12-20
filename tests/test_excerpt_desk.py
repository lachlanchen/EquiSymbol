"""File and image transport, including refusals and the original strip under type."""

import pytest
from types import SimpleNamespace as NS
from PIL import Image
from equisymbol import excerpt_desk as desk
from equisymbol.paired_excerpts import Instruction, Print, write, question
from equisymbol.scan_alphabet import Leaf, Item
from radial.stream_folio import Folio, Glyph, png
from radial.ilm.tokens import vocabulary, lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.visual_workspace import encoded, received


def fixture():
    plane = Image.new("RGB", (123, 180), "white")

    def glyph(x, w, fill):
        b = (x, 15, x + w, 36)
        plane.paste(fill, b)
        return Glyph.from_image(plane.crop(b), box=b)

    item = Item(glyph(10, 18, "gray"), glyph(40, 10, "black"), Folio(()), "金文")
    leaf = Leaf(plane, 0, (item,), "ready", True)
    printer = Print([None, "金文"])

    def ask(value):
        plan = Instruction(1, ("type", "drawing"), {})
        return question(value), plan, write(plan, leaf, None, printer)

    reader = NS(open=lambda raw: NS(leaf=leaf, ask=ask))
    return desk.Excerpts(reader, {"result": False}), encoded(png(plane))


def test_post():
    work, page = fixture()
    q = "Show the drawing."
    cells = Carrier.make(lexicon(), question(q)).payload
    same = None
    for req in [
        {"text": q},
        {"eqg": encoded(cells)},
        {"tokens": {"vocabulary": "native", "ids": vocabulary().encode(q)}},
    ]:
        obj = work.submit({"op": "excerpt", "source": page, "question": req})
        rec = obj["record"]
        assert "reading" not in rec["camera"]["items"][0]
        assert [p["box"][0] for p in rec["pieces"]] == [40, 10]
        assert obj["files"]["question.eqg"] == encoded(cells)
        assert obj["files"]["runs/1-source.png"] != obj["files"]["runs/1.png"]
        answer = received(obj["files"]["answer.eqg"])
        assert same in (None, answer)
        same = answer
        assert len(Carrier.receive(lexicon(), answer).ink) == 3


def test_refuse_extra():
    work, page = fixture()
    value = dict(
        op="excerpt", source=page, question={"text": "Please show the writing."}
    )
    for q in [
        {},
        None,
        [],
        {"eqg": encoded(b"fake")},
        {"text": " ", "target": 0},
        {"text": "x" * 257},
    ]:
        with pytest.raises(ValueError):
            work.submit(dict(value, question=q))
    with pytest.raises(ValueError):
        work.submit(dict(value, answer="X"))
    with pytest.raises((ValueError, OSError)):
        work.submit(dict(value, source=encoded(b"123")))


def test_mount():
    server = NS(files={"/see": (b"<nav></nav>", "text/html")})
    desk.mount(server)
    assert b'href="/excerpts"' in server.files["/see"][0]
    assert b'id="example" hidden' in server.files["/excerpts"][0]
    assert "/leaf.png" not in server.files
    with desk.serve(None, {}, 0, png(Image.new("RGB", (30, 30)))) as srv:
        assert srv.files["/"][0] == srv.files["/excerpts"][0]
        assert b'id="example" hidden' not in srv.files["/"][0]
