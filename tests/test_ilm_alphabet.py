"""Exercise the open alphabet on synthetic *ink*, including ambiguous inputs."""

from dataclasses import replace
import numpy as np
import pytest
from PIL import Image, ImageDraw
import torch

from radial.ilm.language import Input, Folio, Glyph
from radial.ilm.alphabet import Gate, Hit, Alphabet, _best
from radial.ilm.mark_encoder import Encoder
from radial.ilm.impressions import mask


@pytest.fixture
def net():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3287)
        return Encoder().eval()


def draw(i, colour="black"):
    p = Image.new("RGBA", (27 + i, 34), (255, 75, 255, 0))
    d = ImageDraw.Draw(p)
    if i:
        d.line([(1, 8), (14, 5 + 2 * i), (17, 31), (5 + 2 * i, 12)], fill=colour, width=2)
        d.rectangle((9, 6 + i, 12, 6 + i * 2), fill=colour)
    return Glyph.from_image(p)


def tape(*xs):
    return Input().stream(Folio(tuple(draw(x) if isinstance(x, int) else x for x in xs)))


@pytest.mark.parametrize("compact", [True, False])
def test_column_and_provenance(net, compact):
    a = tape(0, 1, 2, 3, 4, 5)
    b = tape(0, 0, 6, 3, 0, 7)
    q = tape(7, 0, 2, 6, 3)
    index = Alphabet(net, a, b, compact=compact)
    assert index.vector_bytes == 5 * 128 * 2 * (1 if compact else 4)
    r = index.align(q, chunk=2)
    assert [x and (x.position, x.view) for x in r.hits] == [(5, 1), None, (2, 0), (2, 1), (3, 0)]
    assert r.original(0).visual.cells == q.cells[:1]
    assert r.original(0).copy.apply(q).origin[0]["position"] == 0
    assert r.candidate(0).copy.apply(a).origin[0]["position"] == 5
    assert r.candidate(0, witness=True).visual.cells[0] == b.cells[5]
    with pytest.raises(ValueError):
        r.candidate(0).copy.apply(b)
    assert r.candidate(1) is None
    assert r.return_at(1, Gate(-1, 0)).origin[0]["position"] == 1
    assert r.visual(Gate(-1, 0)).cells == tape(5, 0, 2, 2, 3).cells
    assert r.visual(Gate(2, 0)).cells == q.cells
    assert not r.projection(Gate(-1, 0)).text
    assert r.visual(Gate(-1, 0)).projection.holes == tuple(range(len(q)))
    assert all(h.other != h.position for h in r.hits if h)
    for i in [-1, 5, True]:
        with pytest.raises(IndexError):
            r.original(i)


def test_two_ties_and_different_view(net):
    a = tape(1, 2, 3, 4, 5, 6)
    b = tape(0, 6, 4, 2, 1, 0)
    q = tape(6, 4, 1, 2)
    ix = Alphabet(net, a, b)
    for chunk in (1, 2, 3, 4, 8):
        r = ix.align(q, chunk=chunk)
        assert [(h.position, h.other, h.gap) for h in r.hits] == [
            (1, 5, 0.0),
            (2, 3, 0.0),
            (0, 4, 0.0),
            (1, 3, 0.0),
        ]
        assert r.visual(Gate(-2, 0)).cells == q.cells


@pytest.mark.parametrize("chunk", [1, 3, 8, 1024])
def test_exhaustive_integer_oracle(chunk):
    rng = np.random.default_rng(172)
    keys = rng.integers(-127, 128, (3, 21, 128), dtype=np.int8)
    keys[0, 0] = 127
    keys[1, 4] = keys[0, 0]
    shown = rng.integers(0, 2, (3, 21), dtype=np.int8).astype(bool)
    shown[0] = True
    q = rng.integers(-127, 128, (97, 128), dtype=np.int8)
    q[0] = 127
    output = list(
        _best(torch.tensor(q), torch.tensor(keys), torch.tensor(shown), range(21), True, chunk)
    )
    for x, y in zip(q.astype(np.int64), output, strict=True):
        vals = keys @ x
        vals[~shown] = -(10**12)
        scores = vals.max(0)
        a, b = np.argsort(-scores, kind="stable")[:2]
        assert (y.position, y.other, y.view) == (a, b, vals[:, a].argmax())
        assert y.score == int(scores[a]) / 127**2
        assert y.runner_up == int(scores[b]) / 127**2
        assert y.gap == int(scores[a] - scores[b]) / 127**2


def test_labels_do_not_change_embeddings(net):
    src = Input().stream("文人")
    q = src.blind()
    tagged = Alphabet(net, src, compact=True).align(q)
    blind = Alphabet(net, src.blind(), compact=True).align(q)
    assert tagged.hits == blind.hits
    assert tagged.projection(Gate(-1, 0)).text == "文人"
    assert blind.projection(Gate(-1, 0)).text is None
    assert tagged.candidate(0).projection.text == "文"
    assert tagged.original(0).projection.text is None


def test_invalid_or_changed(net):
    with pytest.raises(ValueError):
        Alphabet(net, tape(0))
    with pytest.raises(ValueError):
        Alphabet(net, tape(0, 1), tape(1, 2))
    with pytest.raises(ValueError):
        Alphabet(net, tape(1, 2), tape(1))
    ix = Alphabet(net, tape(3))
    single = ix.align(tape(2)).hits[0]
    assert single.other is single.runner_up is None
    assert single.gap == float("inf")
    assert ix.align(tape(0)).hits == (None,)
    with pytest.raises(ValueError):
        Gate.calibrate([single])
    with pytest.raises(ValueError):
        ix.align(tape(1), chunk=False)
    assert mask(draw(0)) is None
    with torch.no_grad():
        next(net.parameters()).add_(1)
    with pytest.raises(ValueError):
        ix.align(tape(1))


def test_strict_cut_and_short_calibration():
    unit = Hit(0, 0, 0.5, 1, 0.25, 0.25)
    assert Gate.calibrate([unit] * 18) == Gate(float("inf"), float("inf"))
    g = Gate.calibrate([unit] * 19)
    assert g == Gate(0.5, 0.25)
    assert not g.accepts(unit)
    assert not g.accepts(replace(unit, score=0.51))
    assert g.accepts(replace(unit, score=0.51, gap=0.26))
    with pytest.raises(ValueError):
        Gate(float("nan"), 0)
    with pytest.raises(ValueError):
        Gate(0.9, -1)
    with pytest.raises(ValueError):
        Gate.calibrate([None])
