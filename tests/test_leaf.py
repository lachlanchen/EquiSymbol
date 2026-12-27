"""Wire and geometric properties, independent of the language weights."""

from base64 import b64encode, b64decode
from io import BytesIO
from types import SimpleNamespace
from hashlib import sha256
import json

from PIL import Image, ImageDraw
import pytest
import torch

from equisymbol import leaf
from equisymbol.leaf import server
from equisymbol.leaf.__main__ import arguments, take
from equisymbol.ink_span import answer
from equisymbol.united import Reader
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue.reading_edition import printed
from radial.ilm.tokens import lexicon, vocabulary
from radial.stream_folio import png


def image(d):
    im = Image.new("RGB", (61, 26), (255, 255, 255))
    ImageDraw.Draw(im).line((1, d, 41, 21 - d), fill=(58, d, 24), width=2)
    return im


class Tiny:
    optical = None
    language = None

    def read(self, page, second=None, auto=None):
        # A synthetic crop. It can hold a symbol outside every known alphabet.
        box = [0, 0, 44, 24]
        q = [(0, 0, 45, 24)]
        glyph = leaf.optics.boxes_image(page, [box])
        packet = Carrier.make(lexicon(), glyph)
        pic, pos = printed(packet)
        return answer.Answer(
            "complete", [box], q, None, (0, 1), 1.0, packet.payload, pic, pos
        )


@pytest.fixture
def desk():
    return leaf.Desk(Reader(Tiny()), {"test": True})


def test_api_contents(desk, tmp_path):
    page = image(5)
    data = desk.read(page, "一")
    assert data.report["boxes"] == [[0, 0, 44, 24]]
    assert data.files["answer.eqg"] == data.files["source.eqg"]
    for path, key in data.report["hashes"].items():
        assert sha256(data.files[path]).hexdigest() == key
    folder = tmp_path / "paper"
    data.save(folder)
    assert json.loads((folder / "reading.json").read_bytes()) == data.report
    with pytest.raises(FileExistsError):
        data.save(folder)
    with pytest.raises(ArithmeticError):
        leaf.check_answer(
            image(1),
            data.report["boxes"],
            data.files["answer.png"],
            data.files["answer.eqg"],
            data.report["decision"]["places"],
        )


def test_options(desk, monkeypatch):
    eyes = [image(5), image(8), image(11), image(2)]

    def geometry(net, img, adaptive):
        assert adaptive
        return [(0, 0, img.width, img.height)], torch.randn(1, 3)

    monkeypatch.setattr(leaf.camera, "geometry", geometry)
    monkeypatch.setattr(leaf.optics, "project", lambda eye, language, v: v)
    monkeypatch.setattr(
        leaf.network, "score", lambda lang, v, plan: torch.tensor([[0.3, 0.7]])
    )
    z = desk.read(*eyes[:2], eyes[2:])
    assert z.report["ordinal"] == 2 and z.report["packed"] and not z.report["sheet"]
    assert z.files["answer.eqg"] == z.files["choice-2.eqg"]
    tape = Carrier.receive(lexicon(), z.files["answer.eqg"])
    assert (
        tape.ink.cells[0].original().convert("L").tobytes()
        == eyes[-1].crop((1, 0, 42, 26)).convert("L").tobytes()
    )
    assert z.report["boxes"] == [[1, 174, 42, 200]]


def test_web_equivalence(desk):
    page = image(5)
    payload = dict(
        passage=dict(kind="image", value=b64encode(png(page)).decode()),
        ask=dict(kind="text", value="月亮"),
    )
    a = server.respond(desk, payload)
    payload["ask"] = dict(kind="tokens", value=vocabulary().encode("月亮"))
    b = server.respond(desk, payload)
    payload["ask"] = dict(kind="glyphs", value=a["files"]["answer.eqg"])
    c = server.respond(desk, payload)
    assert a["report"]["hashes"] == b["report"]["hashes"]
    assert b64decode(c["files"]["answer.png"]) == b64decode(a["files"]["answer.png"])
    assert a["files"]["question.png"] != c["files"]["question.png"]


@pytest.mark.parametrize(
    "raw",
    [
        {},
        dict(kind="path", value="/etc/hosts"),
        dict(kind="image", value="!"),
        dict(kind="glyphs", value=".."),
        dict(kind="tokens", value="漢"),
        dict(kind="image", value=b64encode(b"not-an-image").decode()),
    ],
)
def test_bad_wire(raw):
    with pytest.raises((OSError, ValueError)):
        server.part(raw)


def test_bad_joins(desk):
    for choices in [[1], ["a"] * 7, "bad"]:
        with pytest.raises(ValueError):
            desk.read("漢", "問", choices)
    with pytest.raises(ValueError):
        desk.read("空")
    with pytest.raises(ValueError):
        desk.read(image(1), None, ["水", "火"])
    with pytest.raises(ValueError):
        leaf.Desk(SimpleNamespace(model=1, choices=SimpleNamespace(model=2)), {})
    with pytest.raises(ValueError):
        leaf.Desk(desk.reader, {}, SimpleNamespace(net=object()))


def test_cli_and_files(tmp_path):
    p = tmp_path / "sheet.png"
    p.write_bytes(png(image(3)))
    cli = arguments(
        ["--passage-image", str(p), "--ask-tokens", "[1,4]", "--out", str(tmp_path)]
    )
    assert take(cli, "passage").size == (61, 26) and take(cli, "ask") == [1, 4]
    with pytest.raises(SystemExit):
        arguments(["--serve", "--ask", "text"])
    with pytest.raises(SystemExit):
        arguments(["--check", "--execution", "direct"])
    with pytest.raises(ValueError):
        take(arguments(["--ask-tokens", "1", "--out", "x"]), "ask")
    with pytest.raises(ValueError):
        leaf.photo(b"")
    with pytest.raises(ValueError):
        ink = BytesIO()
        image(1).save(ink, "BMP")
        leaf.photo(ink.getvalue())
