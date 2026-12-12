from pathlib import Path
import numpy as np
from PIL import Image
import pytest

from radial.stream_actions import Spellings, Alphabet
from radial.stream_codec import StreamCodec
from radial.stream_tape import Joint
from radial.stream_folio import Glyph, Folio
from radial.stream_raster import Tiles
from radial.stream_foreign_words import bind, output, native_message, FIRST, OPEN, CLOSE
from radial.stream_local_words import Message, Line
from radial.stream_visual_slots import ROOT


@pytest.fixture(scope="module")
def state():
    if not (ROOT / "tokenizer.json").exists():
        pytest.skip("local partner needed")
    spelling = Spellings(Tiles.load())
    home = Path(__file__).resolve().parents[1]
    codec = StreamCodec.load(home / "models/glyph-stream/bytes.json")
    active = Joint(Alphabet.qwen(spelling))
    assert active.start == FIRST
    native = Joint(Alphabet.native(spelling, codec))
    arbitrary = Glyph.from_image(
        Image.fromarray(np.random.default_rng(903).integers(0, 256, size=(16, 17, 4), dtype="u1")),
        text="Q",
    )
    unknown = Glyph.from_image(Image.new("RGB", (26, 19), (0, 100, 0)))
    return native, active, Folio((arbitrary, unknown))


def test_safe_reserved():
    with pytest.raises(ValueError):
        bind(lambda s: [CLOSE], Message(Line(("X", 1))))


def test_same_pixels_both_arms(state):
    a, b, pool = state
    case = Message(
        Line(("Read ", 9, "<|im_start|>")), Line((7, "A", 9, "B")), Line(("这里", 9, "é", 7, 7))
    )
    ordinary = case.bind(a.alphabet.encode)
    decoded = native_message(a, ordinary)
    for handles in (True, False):
        r = bind(b.alphabet.encode, decoded, handles=handles)
        assert r.prompt.count(OPEN) == 2 and r.prompt.count(CLOSE) == 1
        assert [x for x in r.prompt if x >= FIRST] == [FIRST, FIRST + 1, FIRST + 1]
        assert r.objects == ordinary.objects == (7, 9)
        answer = output(b, a, pool, r.target, handles=handles)
        assert answer.stop == "eos" and answer.valid_utf8
        assert answer.addresses == (1, 0, 0)
        assert answer.projection == "这里\ufffcé\ufffc\ufffc"
        assert answer.visual.cells[-1].rgba == answer.visual.cells[-2].rgba == pool.cells[0].rgba
        assert answer.visual.cells[2].rgba == pool.cells[1].rgba


def test_literal_markers_are_text(state):
    a, b, pool = state
    raw = output(b, a, pool, b.alphabet.encode("[G2]"))
    assert raw.projection == "[G2]" and not raw.addresses and raw.stop == "cap"
    with pytest.raises(ValueError):
        output(b, a, pool, (CLOSE, 1))
    with pytest.raises(ValueError):
        output(b, a, pool, (FIRST + 2, CLOSE))
    with pytest.raises(ValueError):
        output(b, a, pool, (OPEN,))
    with pytest.raises(ValueError):
        output(b, a, pool, (FIRST,), handles=True)
    with pytest.raises(ValueError):
        bind(b.alphabet.encode, Message(Line((1,)), None, Line((3,))))


def test_partial_unicode_and_unmatched_byte(state):
    a, b, pool = state
    parts = tuple(b.alphabet.lookup[bytes([p])] for p in "語".encode())
    out = output(b, a, pool, (*parts, CLOSE))
    assert out.projection == "語"
    broken = output(b, a, pool, (*parts[:2], FIRST, *parts[2:]))
    assert broken.raw is None and not broken.valid_utf8 and len(broken.visual) == 4
    assert broken.visual.cells[2].rgba == pool.cells[0].rgba
