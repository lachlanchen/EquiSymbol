from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from radial.stream_dispatch import Gate, ARMS, DIM
from radial.stream_folio import Glyph, Folio
from research.check_stream_dispatch import select
from research.emit_stream_dispatch import partition, MODEL


def test_raster_replay():
    gate = Gate.load(MODEL)
    rng = np.random.default_rng(84855)
    for n in [1, 2, 32, 241, 1024]:
        glyphs = [Glyph(2, 3, rng.bytes(24)) for _ in range(6)]
        src = Folio(tuple(glyphs[j] for j in rng.integers(len(glyphs), size=n)))
        chosen = gate.score(src)
        independent, p = select(src, gate.weights)
        assert chosen.arm == independent
        np.testing.assert_allclose(p, chosen.probabilities, rtol=0, atol=1e-13)


def test_partition():
    choices = [dict(selected=k) for k in ARMS]
    assert partition(choices, [2, 2, 1, 2, 0]) == dict(picture=[4], field=[2], illustrated=[0, 1, 3])
    assert not any(partition(choices, []).values())


def test_unseen_glyph_even_without_text():
    a = Glyph(1, 1, bytes((11, 45, 12, 255)))
    b = replace(a, rgba=bytes((12, 45, 12, 255)))
    x, y = [Folio((g,)) for g in (a, b)]
    from radial.stream_dispatch import row, cells

    w = np.zeros((DIM + 1, 3), dtype="f4")
    for k, t in row(cells(x)):
        w[k, 0] += t
    for k, t in row(cells(y)):
        w[k, 0] -= t
    gate = Gate(w)
    assert gate.score(x).arm == ARMS[0] and gate.score(y).arm == ARMS[1]
    wrong = replace(a, text="a", suggested="b")
    assert gate.score(Folio((wrong,))) == gate.score(x)


def test_bad_digest():
    with pytest.raises(ValueError):
        Gate.load("f" * 64, root=Path.cwd())
