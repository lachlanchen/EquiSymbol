"""Switching readers should never silently reinterpret a paired observation."""

import pytest
from equisymbol.glyphs import _input
from equisymbol.paired_stream import PairedStrip
from equisymbol.compose import compose
from equisymbol.day.workbook import BadInput, inputs


def test_screenshot_round_trip():
    a = compose("AB").page
    b = compose("BC").page
    x = PairedStrip(a.ink, b.ink)
    f = _input(x.eqr)
    row = dict(mode="lens", reader="printed", page=f, question=f, previous=None)
    p, q, previous = inputs(row)
    assert previous is None and p[0] == q[0] == "paired"
    assert all(PairedStrip.from_observation(v[1]) == x for v in [p, q])
    for other in [
        dict(reader="cited"),
        dict(previous=f),
        dict(previous=_input(b"not a question")),
        dict(reader="unified"),
        dict(page=_input(x.eqr[:-1])),
    ]:
        with pytest.raises(BadInput):
            inputs(dict(row, **other))
    for question in [_input("木"), _input(b.eqg)]:
        _, q, _ = inputs(dict(row, question=question))
        assert q[0] != "paired"


def test_question_limit():
    a = compose("x" * 257).page.ink
    f = _input(PairedStrip(a, a).eqr)
    row = dict(mode="lens", reader="printed", page=f, question=f, previous=None)
    with pytest.raises(BadInput):
        inputs(row)
    assert len(inputs(dict(row, question=_input("Which?")))[0][1]) == 257
