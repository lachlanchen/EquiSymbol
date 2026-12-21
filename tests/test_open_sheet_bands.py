from io import BytesIO
import json

from PIL import Image
import pytest

from equisymbol.visual_dialogue import (
    banded_page as b,
    open_sheet,
    layout,
    reading,
    ink,
)
from radial.stream_folio import Glyph, png

pytest_plugins = ["test_shared_reader"]


@pytest.fixture
def example(monkeypatch, loaded):
    loaded.proc.tokenizer.convert_tokens_to_ids = {"<|vision_end|>": 151653}.__getitem__
    monkeypatch.setattr(b, "PIECE", 160)

    def receive(data):
        frame = ink.photo(data)
        return reading.take(
            layout.Page.take(frame, (layout.Place((0, 0, *frame.size), 0, 1),))
        )

    monkeypatch.setattr(loaded.camera, "ingest", receive)
    reader = b.extend(loaded)
    pic = Image.new("RGBA", (16, 37))
    for i in range(pic.height):
        pic.paste((i * 5, 19, 98, 255), (0, i, 13, i + 1))
    return reader, pic


def test_bands(example, loaded):
    reader, pic = example
    assert (
        loaded.camera is reader.camera
        and reader.lock is loaded.lock
        and loaded.net is reader.net
    )
    assert b.extend(reader) is reader
    data = png(pic)
    obj = reader.inspect(data)
    sheet = reader.inspect(pic)
    assert obj == sheet and obj.picture().tobytes() == ink.photo(data).tobytes()
    assert obj.inspect() == dict(
        positioned=True, regions=4, size=(16, 37), heights=[9, 9, 9, 10]
    )
    assert [x.line for x in obj.positions] == [0, 1, 2, 3]
    assert obj.positions[-1].box == (0, 27, 16, 37)
    clean = b.restore(obj.assets())
    assert clean == obj
    assert b.restore(obj.layers[0].assets()) == obj.layers[0]
    updated = clean.replace(2, Glyph.from_image(Image.new("RGB", (16, 9), (100, 0, 0))))
    rebuilt = clean.picture()
    rebuilt.paste((100, 0, 0), (0, 18, 16, 27))
    assert rebuilt.tobytes() == updated.picture().tobytes()
    assert updated.layers[0] is obj.layers[0] or updated.layers[0] == obj.layers[0]
    assert updated.picture().tobytes() != obj.picture().tobytes()
    for index in [-1, False, 4, 1.0]:
        with pytest.raises(ValueError):
            obj.replace(index, obj.layers[0].glyphs.cells[0])


def test_ask(example):
    reader, pic = example
    data = reader.inspect(pic)
    assert reader.inspect(data) is data
    query = "What?"
    before = reader.read(query, page=data, mode="full2560", document=False, limit=4)
    with open_sheet.open_page(reader, data) as page:
        after = page.ask(query, document=False, limit=4)
    assert before.answer.feedback == after.answer.feedback
    record, assets = after.export()
    assert record["inputs"]["page"] == data.inspect()
    assert (
        b.restore({k[5:]: v for k, v in assets.items() if k.startswith("page/")})
        == data
    )
    assert b.restore(reader.inspect(query).assets()).spelling() == query


def test_sides_and_order(example):
    reader, pic = example
    assets = reader.inspect(pic).assets()
    edited = dict(assets)
    for k in reading.PAGE:
        edited["band-01/" + k] = assets["band-00/" + k]
    with pytest.raises(ValueError, match="Reassembled"):
        b.restore(edited)
    with pytest.raises(ValueError):
        b.restore(assets | {"extra": b"x"})
    with pytest.raises(ValueError):
        b.restore(
            assets | {b.INDEX: json.dumps({"version": "bands/1", "count": 25}).encode()}
        )
    with pytest.raises(ValueError):
        b.bounds(8192, 8192)
    b.bounds(6250, 9375)
    with pytest.raises(ValueError):
        reader.inspect(b"")
    with pytest.raises(ValueError):
        reader.inspect(Image.new("RGB", (17000, 1)))


def test_oriented(example):
    reader, pic = example
    out = BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    pic.convert("RGB").save(out, format="JPEG", exif=exif)
    got = reader.inspect(out.getvalue())
    assert got.size == (37, 16)
    assert got.picture().tobytes() == ink.photo(out.getvalue()).tobytes()
    out = BytesIO()
    pic.save(
        out,
        format="PNG",
        save_all=True,
        append_images=[Image.new("RGBA", pic.size, (255, 0, 0, 255))],
    )
    with pytest.raises(ValueError):
        reader.inspect(out.getvalue())
