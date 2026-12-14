from dataclasses import replace
import pytest
import torch
from radial.stream_scalar_layout import plan, interpret
from radial.stream_scalar import split, Reading
from radial.stream_folio import Folio, Glyph
from radial import stream_flow as spatial


def observation():
    a = Glyph(2, 3, b"\x10\x20\x30\xff" * 6, box=(0, 0, 2, 3), method="ink", suggested="Y")
    b = Glyph(1, 1, b"\xff" * 4, line=1, method="layout", text=" ")
    c = replace(a, line=1, box=(0, 5, 2, 8), suggested="Z")
    return Reading(Folio((a, b, c)), tuple(split(ord(c)) for c in "X.雪"), (-0.1, -0.8, -10.0))


@pytest.mark.parametrize("letter", spatial.LABELS)
def test_layout_never_removes_a_picture(letter):
    model = spatial.Model().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.net[-1].bias[spatial.LABELS.index(letter)] = 3.0
    source = observation()
    x = interpret(model, source)
    assert x.mapping.value == "X" + letter + "雪"
    assert x.mapping.positions == ((0, 1, 2) if letter else (0, 2))
    assert x.quote(0, len(x.mapping.value)) == source.original
    y = interpret(model, source, confidence=0.5)
    assert y.mapping.value == "X" + letter + spatial.UNKNOWN
    assert (
        y.letters[-1] is None
        and y.quote(len(y.letters) - 1, len(y.letters)).cells[-1].rgba == source.original.cells[-1].rgba
    )
    assert y.quote(len(y.letters) - 1, len(y.letters)).cells[-1].box == (0, 5, 2, 8)


def test_ordinary_newline_cannot_drop_physical_ink():
    q = spatial.Model().eval()
    z = plan(q, "x\ny", [((0, 0, 1, 1), "ink", i) for i in range(3)])
    assert not z.breaks and z.apply().value == "x\ny"
    with pytest.raises(ValueError):
        plan(q, "x", [((0, 0, 1, 1), "layout", 1)])
    with pytest.raises(ValueError):
        interpret(q, replace(observation(), logp=(0.0, 0.0, float("nan"))))
