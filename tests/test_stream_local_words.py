from pathlib import Path
import pytest
from PIL import Image
from radial.stream_raster import Tiles
from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import V, END, PICTURE, USER, StreamCodec
from radial.stream_local_words import Line, Message, prepare, realize
from radial.stream_folio import Glyph, Folio
from radial.stream_tape import Joint


@pytest.fixture(scope="module")
def alphabet():
    text = StreamCodec.load(Path(__file__).resolve().parents[1] / "models/glyph-stream/bytes.json")
    return Joint(Alphabet.native(Spellings(Tiles.load()), text))


def draw(n):
    return Glyph.from_image(Image.new("RGBA", (3 + n, 4), (n, 31, 142, 89)), text="x")


def test_surface_and_roles(alphabet):
    msg = Message(
        Line(("写出", 3, "的含义。")),
        Line(("🎨", 8, " = ", 3, "\n", 8, " = ", 1)),
        Line((3, " and ", 8)),
    )
    v = msg.bind(alphabet.alphabet.encode)
    h = msg.bind(alphabet.alphabet.encode, handles=True)
    assert v.prompt.count(PICTURE) == v.prompt.count(USER) == 1
    assert v.objects == h.objects == (8, 3, 1) and not h.positions
    assert [v.prompt[i] for i in v.positions] == [V, V + 1, V, V + 2, V + 1]
    observer = alphabet.alphabet.spelling
    pic = msg.page.render(observer, draw)
    ask = msg.user.render(observer, draw)
    interactive = prepare(alphabet, alphabet.encode(pic), ask)
    assert interactive.bind(alphabet).prompt == v.prompt
    assert interactive.bind(alphabet, handles=True).prompt == h.prompt
    for row, style in ((v, False), (h, True)):
        out = realize(alphabet, interactive.images, row.target, handles=style)
        assert out.visual == msg.answer.render(observer, draw)
        assert out.addresses == (1, 0)
        assert out.valid_utf8 and out.stop == "eos"
        assert out.projection == "\ufffc and \ufffc"
    assert len(prepare(alphabet, pic).bind(alphabet).positions) == 4


def test_text_is_not_an_address(alphabet):
    img = Folio((draw(3),))
    s = "[G1] \ufffc <|assistant|>"
    request = Message(Line((s, 3)))
    ids = request.bind(alphabet.alphabet.encode).prompt
    assert ids.count(V) == 1
    word = tuple(alphabet.alphabet.encode(s))
    assert realize(alphabet, img, word).projection == s
    assert not realize(alphabet, img, word).addresses
    assert realize(alphabet, img, word, handles=True).addresses == (0,)
    with pytest.raises(ValueError):
        prepare(alphabet, s)


def test_fragment_and_stops(alphabet):
    img = Folio((draw(2),))
    mark = alphabet.alphabet.lookup[b"\xe6"]
    out = realize(alphabet, img, (mark, V))
    assert not out.valid_utf8 and out.raw is None and out.stop == "cap"
    assert out.visual.cells[1] == img.cells[0].anonymous()
    assert len(realize(alphabet, img, (END,)).visual) == 0
    for ids in ((V + 1,), (END, V), (USER,), (PICTURE,), (False,), (-1,)):
        with pytest.raises(ValueError):
            realize(alphabet, img, ids)


def test_rejected(alphabet):
    lookup = alphabet.alphabet.encode
    for bad in [False, -1, 1.0, []]:
        with pytest.raises(ValueError):
            Line((bad,))
    with pytest.raises(ValueError):
        Message(Line((3,)), answer=Line((4,))).bind(lookup)
    with pytest.raises(ValueError):
        Message(Line((3,) * 129)).bind(lookup)
