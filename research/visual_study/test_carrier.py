"""One role-free stream must still work after editing a previously unseen mark."""

import base64
import pytest
from radial import stream_exchange as exchange
from radial.stream_folio import Glyph, Folio
from radial.stream_selection_base import lexicon
from equisymbol.strip_writer import paper, Choice
from equisymbol.visible_reply import Carrier, Display, material
from equisymbol.book_study import annotate


def glyph(v):
    return Glyph(2, 5, bytes([116, v, 90, 140]) * 10)


@pytest.fixture(scope="module")
def joint():
    return lexicon()[1]


def test_full_exact_same(joint):
    named = paper(joint, "glyph 水 𒀀")
    x = Carrier.make(joint, named)
    assert not x.unidentified and x.ink == named
    assert "".join(x.characters) == "glyph 水 𒀀"
    assert all(i < joint.static for i in x.addresses)
    v = material(joint, {"tokens": list(x.addresses)})
    assert v.text == "".join(x.characters)


def test_word_and_shape(joint):
    x, y = glyph(6), glyph(7)
    original = Folio((x, *paper(joint, "舊").cells, x, y))
    mixed = Carrier.make(joint, original)
    assert mixed.unidentified == ((0, 0), (2, 0), (3, 1))
    assert mixed.ink == original
    assert mixed.addresses[0] == mixed.addresses[-2] == joint.start
    assert mixed.addresses[-1] == joint.start + 1
    assert mixed.characters == (None, "舊", None, None)
    assert mixed.corrections == 0
    display = Display(joint)
    display.add("observed", original)
    display.add("working", original)
    report = display.seal()
    record = report["streams"]["observed"]
    assert len(report["shapes"]) == 3 and record["text"] is None
    assert original == material(joint, {"packet": record["packet"]})
    assert base64.b64decode(record["packet"], validate=True) == mixed.payload


def test_one_factor_correction_and_binding(joint):
    written = Carrier.make(joint, Folio((glyph(3), glyph(4))))
    changed = bytearray(written.payload)
    changed[exchange.HEADER.size] ^= 0x01
    read = Carrier.receive(joint, bytes(changed))
    assert read.corrections == 1 and read.ink == written.ink
    bad = bytearray(written.payload)
    bad[8] ^= 1
    with pytest.raises(ValueError):
        Carrier.receive(joint, bytes(bad))
    with pytest.raises(ValueError):
        Carrier.receive(joint, written.payload[:-1])


def test_context_boundaries():
    steps = [
        Choice("copy", 1, 5, 0.5, 4),
        Choice("literal", 1, 1, 0.7, 1),
        Choice("stop", -1, 0, 0.91, 1),
    ]
    data = annotate(steps, 3)
    assert data[0]["witness"] == [
        dict(field="page", begin=1, end=3),
        dict(field="separator", begin=0, end=2),
        dict(field="question", begin=0, end=1),
    ]
    assert data[0]["addresses"] == 4
    assert data[1]["witness"] == [dict(field="palette", begin=1, end=2)]
    assert data[2]["start"] == data[2]["end"] == 6


def test_empty_and_long(joint):
    for v in (Folio(()), paper(joint, "abc" * 1600)):
        assert Carrier.make(joint, v).ink == v
