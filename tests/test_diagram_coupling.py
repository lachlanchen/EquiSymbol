"""Interventions on identity, layout and a previously unseen physical mark."""

import numpy as np
import pytest
from PIL import Image
from equisymbol.visual_dialogue import diagram_coupling as m
from radial.stream_folio import Glyph, Folio


def assigned(layouts, v, b, c, d):
    logits = np.empty((4, 4))
    for r, s in enumerate(layouts):
        for i in range(4):
            logits[r, s.tag[i]] = v[i] + b[s.slot[i]] + c[s.tag[i]] + d[r]
    return logits


def test_latin():
    for dim in ("tag", "slot"):
        for i in m.ORDER:
            assert sorted(getattr(x, dim)[i] for x in m.CROSSED) == list(m.ORDER)
    assert len({(x.tag[i], x.slot[i]) for i in m.ORDER for x in m.CROSSED}) == 16
    assert len({(x.tag[i], x.slot[i]) for i in m.ORDER for x in m.TOGETHER}) == 4
    assert m.TOGETHER[0] == m.CROSSED[0]


def test_unique_recovery_and_limit():
    rng = np.random.default_rng(0)
    for _ in range(200):
        q, s, b, c = rng.normal(size=(4, 4))
        z = assigned(m.CROSSED, q, s, b, c)
        result = m.decompose(z)
        for name, raw in zip(
            ("evidence", "position", "marker"), (q, s, b), strict=True
        ):
            assert np.allclose(result[name], raw - raw.mean())
        assert result["energy"]["residual"] < 1e-27
        normal = assigned(m.TOGETHER, q, s, b, c)
        assert np.allclose(result["evidence"], m.shifted(normal, m.TOGETHER).mean(0))
    # An unconstrained label-by-position interaction can imitate evidence exactly.
    values = [1, 10, 5, -1]
    interaction = {(x.slot[i], x.tag[i]): values[i] for x in m.CROSSED for i in m.ORDER}
    w = np.zeros((4, 4))
    for j, x in enumerate(m.CROSSED):
        for i in m.ORDER:
            w[j, x.tag[i]] = interaction[x.slot[i], x.tag[i]]
    assert np.argmax(m.decompose(w)["evidence"]) == 1
    assert m.decompose(w)["energy"]["residual"] == 0


def test_real_glyph_strip_and_foreign_form():
    g = Image.fromarray(
        np.random.default_rng(2005).integers(0, 256, (33, 51, 3), dtype=np.uint8)
    )
    x = Folio((Glyph.from_image(g),))
    question = m.Choices("Which is the matching drawing?", ["alpha", x, "alpha", "竹"])
    assert question.answer(1).glyphs == x
    assert question.answer(1).spelling() is None
    seen = set()
    for layout in m.CROSSED:
        view = question.sheet(layout)
        for i in m.ORDER:
            got = view.return_crop(i)
            assert got.tobytes() == question.plates[i].tobytes()
            assert got.size == question.plates[i].size
        seen.add(view.image.tobytes())
    assert len(seen) == 4


def test_invalid():
    with pytest.raises(ValueError):
        m.rotation(4)
    with pytest.raises(ValueError):
        m.Layout((0, 1, 2, 3), (0, 1, 2, 2))
    with pytest.raises(ValueError):
        m.Choices("Query", ["a"])
    with pytest.raises(ArithmeticError):
        m.decompose(np.full((4, 4), np.nan))
    with pytest.raises(ValueError):
        m.shifted([[1, 2, 3, 4]])
