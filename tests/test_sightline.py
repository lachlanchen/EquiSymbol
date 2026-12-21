"""Check the input and feedback boundaries without sampling any model outputs."""

from types import SimpleNamespace as Rec
import numpy as np
import pytest
from PIL import Image, ImageDraw

from equisymbol.visual_dialogue import sightline as s
from radial.stream_folio import Glyph
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier


class ByteVocabulary:
    def encode(self, text, **kwargs):
        return list(text.encode("utf8"))

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()

    def apply_chat_template(self, *args, **kwargs):
        return args[0][0]["content"][0]["text"]


def test_exact_edits_are_read_again():
    r = s.Reader(None, Rec(tokenizer=ByteVocabulary()), {}, eye=object())
    q = r.inspect("When is gate 7 open?")
    incoming = Carrier.make(lexicon(), q.glyphs)
    assert q == r.inspect(incoming)
    assert " ".join(q.spelling().split()) == "When is gate 7 open?"
    revised = q.replace(q.spelling().index("7"), s.reading.spelled("9").cells[0])
    direct, a = s.native(r.proc, q, None, False, "whole", False)
    edit, b = s.native(r.proc, revised, None, False, "whole", False)
    assert a and b and direct.ids != edit.ids
    assert bytes(edit.ids).decode() == "When is gate 9 open?"
    assert r.compose("What is ", r.inspect("九"), "?").spelling() == "What is 九?"
    symbol = Glyph.from_image(Image.new("RGB", (30, 20), "red"))
    subject = q.replace(1, symbol)
    assert subject.lexical(r.proc.tokenizer) is None
    with pytest.raises(ValueError):
        r.read(q, document=True)
    with pytest.raises(ValueError):
        r.read(q, mode="variable", page=q, document=True)
    with pytest.raises(ValueError):
        r.read(q, limit=513)


def test_stream_reconstitution():
    r = s.Reader(None, None, {})
    image = Image.new("RGB", (256, 128), "white")
    d = ImageDraw.Draw(image)
    d.rectangle((4, 4, 252, 123), outline="navy")
    d.text((14, 24), "Change trains here", fill="black")
    d.text((14, 89), "East 21  West 27", fill="black")
    layer = r.inspect(s.png(image))
    assert isinstance(layer.page, s.layout.Page)
    assert not hasattr(layer.page, "scan")
    assert layer.lexical(None) is None
    assert layer.picture().tobytes() == image.tobytes()
    assert s.reading.restore(layer.assets()).picture().tobytes() == image.tobytes()
    assert len(layer.glyphs) >= 1
    revised = layer.replace(0, Glyph.from_image(Image.new("RGB", (18, 18), "red")))
    assert revised.picture().tobytes() != image.tobytes()
    assert np.array_equal(np.asarray(image), np.asarray(layer.picture()))


def test_requirements():
    with pytest.raises(ValueError):
        s.Reader(None, None, {}, eye=object(), approved=("field",))
    with pytest.raises(ValueError):
        s.write(None, None, -1, None)
    x = s.Reader(None, None, {}, eye=object())
    with pytest.raises(ValueError):
        x.read()
