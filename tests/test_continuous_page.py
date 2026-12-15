"""Check real packed parameters, raw addresses, anonymous colour and image layout."""

from io import BytesIO
import numpy as np
import pytest
from PIL import Image, ImageDraw

from radial import quote_continuous as cli
from radial.page_photograph import PageInput
from radial.continuous_page import Reader, transport
from radial.stream_folio import Glyph, Folio
from radial import stream_scroll as g
from radial.stream_ink_sheet import unpack


def field(i):
    a = np.random.default_rng(i).integers(0, 256, (7, 6, 4), dtype=np.uint8)
    a[2, 3, 3] = 0
    return Glyph(6, 7, a.tobytes(), text="X")


@pytest.fixture(scope="module")
def net():
    return Reader.load()


def test_hidden_labels_and_erasure(net):
    q = Folio((field(2), field(1)))
    page = Folio((field(0), field(2), field(3), field(1), field(0)))
    b, d = net.predict(q, page, g.WINDOWS)
    assert d.windows == 1 and d.candidates == 15
    a = net.short(q, page)
    for x in b.values():
        assert (a.start, a.stop) == (x.left, x.right)
        assert x.visual == a.pictures and all(i.text is None for i in a.pictures.cells)
    assert net.select(q.strip_labels(), page.strip_labels()) == b["aligned"]
    answer = net.predict(q, page, erased=True)
    assert answer == net.predict(Folio((field(8), field(9))), page, erased=True)


def test_absolute_coordinates_and_alternate_scales(net):
    q = Folio((field(100), field(42)))
    page = tuple(field(i % 45) for i in range(1709))
    ref = []

    def bands(a, b, view):
        assert not view.flags.writeable
        other = net.eye.logits(net.eye.observe(q, Folio(page[a:b])))
        assert np.array_equal(view, other)
        ref.append(other)

    outputs, d = net.predict(q, page, g.WINDOWS, record=bands)
    assert d.windows == len(g.windows(len(q), len(page))) > 1
    expected = g.combine(len(q), len(page), ref, g.WINDOWS)
    assert outputs == {m: transport(page, w) for m, w in expected[0].items()}
    assert d == expected[1]
    for m in g.WINDOWS:
        s = net.select(q, page, mode=m)
        assert s == outputs[m]
        assert s.visual == Folio(page[s.left : s.right]).strip_labels()
    assert net.select(q, page).left == outputs["aligned"].left


def test_new_picture_after_first_window():
    page = (field(4),) * 1240 + (field(20),)
    a = transport(page, g.Winner(g.Address(1240, 1), 3.0))
    assert a.visual.cells[0].rgba == page[-1].rgba
    assert a.visual.cells[0].text is None
    error = np.zeros(len(a.packet) * 8, np.uint8)
    for start, n in zip([0, 128, 256, 384], [31, 31, 31, 63], strict=True):
        error[start : start + n] = 1
    address, changes = g.Address.receive(
        (np.packbits(error) ^ np.frombuffer(a.packet, dtype=np.uint8)).tobytes()
    )
    assert tuple(changes) == (31, 31, 31, 63) and address.cells(page) == a.visual


def test_no_cropped_labels_and_reentry():
    a = Image.new("RGBA", (160, 90), "white")
    d = ImageDraw.Draw(a)
    for y in [9, 55]:
        for x in [10, 38, 66, 94, 122]:
            d.rectangle((x, y, x + 15, y + 20), fill=(28, 10, 14, 240))
    stream = BytesIO()
    a.save(stream, "PNG")
    layer = PageInput()
    p, r = layer.part(stream.getvalue())
    assert len(p) == 10 and r["lines"] == 2
    for i, box in enumerate(r["boxes"]):
        assert p.cells[i].rgba == a.crop(box).tobytes() and p.cells[i].text is None
    assert layer.part(p.framed(5))[0] == p


def test_single_image_round_trip(tmp_path):
    page = Image.frombytes("RGBA", (6, 7), field(1).rgba)
    f = tmp_path / "first.png"
    page.save(f)
    dest = tmp_path / "out"
    _, opts = cli.arguments(
        ["--question", "What is visible?", "--source-glyph", str(f), "--output", str(dest)]
    )
    result = cli.run(opts)
    assert result["reading"]["text"] is None
    assert unpack((dest / "answer.html").read_bytes()).cells[0].rgba == page.tobytes()
    with pytest.raises(FileExistsError):
        cli.run(opts)


def test_ranges(net):
    with pytest.raises(ValueError):
        net.select(Folio((field(0),)), tuple())
    with pytest.raises(ValueError):
        net.select(Folio((field(0),)), (None,))
    with pytest.raises(ValueError):
        net.select(Folio((field(0),) * 580), (field(1),) * 381)


def test_token_bytes_unlabelled_photo_and_typed_are_reusable(tmp_path, net):
    import json
    import base64

    parts = tmp_path / "bytes.json"
    split = [b"\xe5", b"\xad\x97x"]
    parts.write_text(json.dumps([base64.b64encode(z).decode() for z in split]))
    layer = PageInput()
    page = cli.assemble(layer, [("--text", "a" * 1200), ("--bytes", str(parts))])
    answer = transport(page.cells, g.Winner(g.Address(1200, 1), 1.0))
    assert page.interpret(answer)["text"] == "字"
    assert len(page.locate(answer)[0]["pieces"]) == 2
    ordinary = layer("字x")
    tokenfile = tmp_path / "tokens"
    tokenfile.write_text("[10941,441]")
    assert cli.assemble(layer, [("--tokens", str(tokenfile))]).cells == layer("Willow").cells
    assert ordinary.cells == page.cells[-2:]
    photo = tmp_path / "no-name.png"
    photo.write_bytes(ordinary.framed(2))
    assert cli.assemble(layer, [("--image", str(photo))]).cells == ordinary.cells
    txt = net.select(ordinary, page.cells)
    assert txt == net.select(layer.part(photo.read_bytes())[0], page.cells)


def test_tampered_frame_cannot_be_a_new_page(monkeypatch):
    import radial.page_photograph as photo

    frame = Folio((field(7),)).framed(1)
    raw = Image.open(BytesIO(frame)).convert("RGBA")
    raw.putpixel((raw.width - 1, raw.height - 1), (1, 2, 3, 4))
    b = BytesIO()
    raw.save(b, format="PNG")

    def fail(*args, **kw):
        raise AssertionError("Should use the full native sheet")

    monkeypatch.setattr(photo, "locations", fail)
    with pytest.raises(ValueError):
        photo.PageInput().part(b.getvalue())
