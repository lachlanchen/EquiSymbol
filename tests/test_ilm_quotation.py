"""Long visual answer transport and coordinate corrections."""

from dataclasses import replace
import numpy as np
import pytest
from radial.stream_folio import Folio, Glyph, LIMIT
from radial.stream_horizon import Span
from radial.ilm.evidence import Selection
from radial.ilm.quotation import quote, deliver
from equisymbol import ILM, Pieces


def mark(i):
    return Glyph(1, 1, bytes((i, 7, 30, 0)))


@pytest.mark.parametrize("length", [1, 95, 96, 97, 192, 193, 2049, LIMIT])
def test_ink_ports(length):
    m = ILM()
    tiles = Folio((mark(180),) * length)
    p = m.stream("A", tiles, "!")
    y = quote(p, np.int64(1), length + 1)
    assert y.visual == tiles and y.projection.text is None
    assert y.copy.apply(p.blind()).visual == tiles
    assert tuple(r["position"] for r in y.origin) == tuple(range(1, length + 1))
    assert len(y.copy.packet) == 96 and y.corrections == (0,) * 6
    # Each of the six independently protected coordinates has one bad bit.
    b = bytearray(y.copy.packet)
    for j in range(0, 96, 16):
        b[j] ^= 64
    repaired = replace(y.copy, packet=bytes(b)).apply(p)
    assert repaired.visual == tiles and repaired.copy == y.copy and repaired.corrections == (1,) * 6
    with pytest.raises(ValueError):
        y.copy.apply(p.replace(0, mark(2)))
    with pytest.raises(ValueError):
        replace(y.copy, expected="bad").apply(p)


def test_duplicate_cannot_redirect():
    p = ILM().stream(Folio((mark(8),) * 400))
    x = quote(p, 14, 124)
    y = quote(p, 20, 130)
    assert x.visual == y.visual and x.copy.packet != y.copy.packet
    with pytest.raises(ValueError, match="location"):
        replace(x.copy, packet=y.copy.packet).apply(p)
    selected = Selection.extract(p.visual, Span(14, 110))
    assert deliver(p, selected) == x
    with pytest.raises(ValueError):
        deliver(p, replace(selected, packet=y.copy.packet))
    with pytest.raises(ValueError):
        deliver(p.replace(15, mark(22)), selected)
    with pytest.raises(TypeError):
        deliver(p, x)


def test_parts_and_labels():
    from equisymbol import TokenBridge

    bridge = TokenBridge.native()
    m = ILM()
    a = "A city " * 17
    b = "川山"
    p = m.stream(Pieces.native(bridge.project(m.stream(a))), b, mark(2))
    y = quote(p, 0, len(p) - 1)
    assert y.projection.text == a + b and y.origin[0]["pieces"] and y.origin[-1]["part"] == 1
    assert Span.receive(y.copy.packet)[0].length > 96
    assert y.copy.apply(p.blind()).projection.text is None
    assert quote(p, 0, len(p)).projection.text is None
    for start, stop in [(False, 1), (0, True), (0.3, 5), (-1, 3), (4, 4), (8, 7), (1, len(p) + 1)]:
        with pytest.raises(ValueError):
            quote(p, start, stop)
    with pytest.raises(ValueError):
        quote(p, 0, LIMIT + 1)
