from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image
from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import StreamCodec
from radial.stream_tape import Joint
from radial.stream_folio import Folio, Glyph
from radial.stream_raster import Tiles
from radial.stream_unified import Layer
from radial.stream_book_camera import Routes, outline, BookOptics


def test_first_accepted():
    def fail(v):
        raise AssertionError(v)

    assert Routes(None, lambda v: None, lambda v: v, fail)(7) == 7
    assert Routes(None)(4) is None
    with pytest.raises(ValueError):
        BookOptics.load(None, Path(__file__), "0")


def test_annotations_use_whole_only():
    a = SimpleNamespace(index=1, label="missing", open="字", whole=SimpleNamespace(label="篆书"))
    assert outline(2, [SimpleNamespace(spelling="水")], [a]) == "题字候选 水\n[G1] \ufffc\n[G2] 篆书"
    assert outline(1, (), []) == "[G1] \ufffc"


def test_no_transcript_import():
    tiles = Tiles.load()
    c = StreamCodec.load(Path(__file__).resolve().parents[1] / "models/glyph-stream/bytes.json")

    def emit(t, source):
        return SimpleNamespace(text=t, source=source)

    mock = SimpleNamespace(tiles=tiles, camera=SimpleNamespace(reader=SimpleNamespace(emit=emit)))
    mix = Joint(Alphabet.native(Spellings(tiles), c))
    layer = Layer(mock, mix)
    ink = np.full((32, 32, 4), 255, dtype="uint8")
    ink[:, :, :3] = tiles.tile("星")[:, :, None]
    ink[0, 0, 3] = 10
    v = Folio((Glyph.from_image(Image.fromarray(ink), text="土"), mix.alphabet.spelling.cell("a")))
    for value in (v, v.framed(), mix.encode(v)):
        response = layer(value)
        assert response.view.text == "\ufffca" and response.folio.fingerprint == v.fingerprint
