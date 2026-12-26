"""End-to-end mark packets. No transcription of the page is required."""

from dataclasses import replace
from hashlib import sha256
from itertools import product

from PIL import Image, ImageDraw
import pytest
import numpy as np

from equisymbol import glyph_page as cli
from equisymbol.visual_dialogue import fragment_page as f, layout
from radial.stream_folio import Glyph, png


def drawing():
    pic = Image.new("RGB", (83, 47), "white")
    pen = ImageDraw.Draw(pic)
    pen.polygon([(17, 0), (30, 18), (10, 2)], fill="#ab2f52")
    pen.arc((8, 1, 44, 43), 0, 253, fill="#03acf1", width=3)
    pen.line((74, 8, 74, 16, 80, 16, 78, 26), fill="black", width=2)
    pic.putpixel((0, 46), (255, 255, 254))
    first = layout.Place((8, 1, 28, 21), 0, 0.97)
    second = layout.Place((20, 12, 70, 39), 0, 0.78)
    return pic, (first, second)


@pytest.mark.parametrize("kind", ["overlap", "blank", "empty", "noise", "pixel"])
def test_transport(kind):
    pic, places = drawing()
    if kind != "overlap":
        places = ()
    if kind == "blank":
        pic = Image.new("RGB", (65, 3), "white")
    if kind == "noise":
        pic = Image.fromarray(
            np.random.default_rng(123).integers(0, 256, (135, 97, 3), dtype=np.uint8)
        )
    if kind == "pixel":
        pic = Image.new("RGB", (1, 1), (255, 254, 255))
    page = layout.Page.take(pic, places)
    source = f.Stream.extract(page)
    raw = source.pack()
    assert all(k.endswith(".eqg") or k == "page.bin" for k in raw)
    bound = f.Stream.unpack(raw)
    assert source == bound and bound.layers() == page
    assert all(x.text is None and x.suggested is None for x in source.marks)
    assert bound.render().tobytes() == pic.tobytes()
    assert bound.render("remainder").tobytes() == page.render("paper").tobytes()
    assert bound.render("words").tobytes() == page.render("words").tobytes()
    assert bound.render("strip").width > 0
    if not places:
        assert all(max(x.width, x.height) <= 32 for x in source.marks)
    if places:
        out = bound.render(changes={0: None})
        assert out.crop(places[1].box).tobytes() == pic.crop(places[1].box).tobytes()


def test_split_cost():
    # Two full levels of alternating splits. Enumerate every admissible cover.
    def total(a):
        if not a.any():
            return [0]
        y, x = np.where(a)
        costs = [16 + 4 * int((x.max() + 1 - x.min()) * (y.max() + 1 - y.min()))]
        if max(a.shape) > 4:
            left, right = np.split(
                a, [max(a.shape) // 2], axis=0 if a.shape[0] > a.shape[1] else 1
            )
            costs.extend(x + y for x, y in product(total(left), total(right)))
        return costs

    rng = np.random.default_rng(22)
    for i in range(80):
        a = rng.random((9, 13)) < i / 80
        im = Image.fromarray(np.uint8(np.where(a, 0, 255))).convert("RGB")
        boxes, cost, base = f.boxes(im)
        assert min(total(a)) == cost == sum(map(f.charge, boxes)) <= base
    im = Image.new("RGB", (32, 32), "white")
    im.putpixel((1, 2), (0, 0, 0))
    im.putpixel((29, 31), (0, 0, 0))
    assert f.boxes(im)[1] == 40


def test_new_pictorial_mark(tmp_path):
    pic, places = drawing()
    first = tmp_path / "old"
    cli.save(first, f.Stream.extract(layout.Page.take(pic, places)))
    symbol = Image.new("RGB", (20, 20), "white")
    ImageDraw.Draw(symbol).line(
        (3, 3, 14, 5, 8, 9, 5, 17, 3, 4), fill="#345678", width=2
    )
    mark = tmp_path / "unknown.png"
    mark.write_bytes(png(symbol))
    new = tmp_path / "edited"
    cli.main(
        ["edit", str(first), "--index", "0", "--mark", str(mark), "--out", str(new)]
    )
    assert cli.read(new).marks[0] == Glyph.from_image(symbol)
    assert cli.read(first).render().tobytes() == pic.tobytes()
    with pytest.raises(FileExistsError):
        cli.save(new, cli.read(first))


def test_invalid_geometry():
    pic, places = drawing()
    source = f.Stream.extract(layout.Page.take(pic, places))
    raw = source.pack()
    key = "marks-000.eqg"
    for bad in ({key: b"0"}, {key: raw[key][1:]}, {"page.bin": b"1"}, {"other": b""}):
        with pytest.raises(ValueError):
            f.Stream.unpack({**raw, **bad})
    # A cheater could recompute the digests. The first mark contradicts
    # the second where they overlap, so the receiver also checks pixels.
    bad = replace(
        source,
        marks=(Glyph.from_image(Image.new("RGB", (20, 20), "red")), *source.marks[1:]),
    )
    with pytest.raises(ValueError, match="Inconsistent"):
        f.Stream.unpack(bad.pack())
    part = raw["page.bin"][:-32]
    part = part[:8] + b"\x00\x00" + part[10:]
    with pytest.raises(ValueError):
        f.parse(part + sha256(part).digest())


def test_public_automatic_front(tmp_path):
    pic, _ = drawing()
    test = tmp_path / "test.png"
    test.write_bytes(png(pic))
    cli.main(["pack", str(test), "--out", str(tmp_path / "marks")])
    test.unlink()
    target = tmp_path / "back.png"
    cli.main(["render", str(tmp_path / "marks"), "--out", str(target)])
    assert Image.open(target).tobytes() == pic.tobytes()
