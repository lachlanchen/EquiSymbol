"""Exercise native visual-state sharing on anonymous glyphs and overlapping windows."""

import numpy as np
import pytest
from radial.ilm import shared, grid
from radial.ilm.forecast import PredictiveReader
from radial.ilm.workbench import ILM
from radial.stream_folio import Folio, Glyph
from radial import continuous_page as base


@pytest.fixture(scope="module")
def r():
    return shared.Reader.bundled()


def alphabet(n=19):
    gen = np.random.default_rng(579)
    return [Glyph(19, 13, gen.bytes(19 * 13 * 4)) for _ in range(n)]


@pytest.mark.parametrize("n,q", [(1, 1), (17, 6), (936, 24), (1, 959), (1321, 57)])
def test_preserves_frozen_outputs_on_overlaps(r, n, q):
    ab = alphabet()
    page = Folio(tuple(ab[j % 17] for j in range(n)))
    query = Folio(tuple(ab[(19 - j) % 19] for j in range(q)))
    current = r.page(page)
    assert len(current.table) == min(17, n)
    reference = base.Reader(r.eye)
    for blank in (False, True):
        a = []
        b = []

        def record(store):
            return lambda i, j, v: store.append(((i, j), v.copy()))

        prediction = current.select(query, erased=blank, record=record(a))
        old = reference.predict(query, page, erased=blank, record=record(b))[0]["aligned"]
        assert prediction == old
        for (bounds, scores), (bounds2, original) in zip(a, b, strict=True):
            assert bounds == bounds2
            np.testing.assert_array_equal(scores, original)
    assert current.select(query, mode="prefix") == reference.select(query, page, mode="prefix")


def test_effect_and_erasure(r):
    targets = PredictiveReader.bundled()
    alphabet_ = alphabet()
    page = Folio(tuple(alphabet_ * 55))
    qs = [Folio(tuple(alphabet_[i : i + n])) for i, n in ((0, 12), (4, 12), (1, 16))]
    values = r.page(page).fields(qs)
    assert np.array_equal(values.erased[0], values.erased[1])
    assert not np.array_equal(values.whole[0], values.whole[1])
    for field in ("whole", "erased", "effect"):
        ref = grid.encode(targets, qs, page, kind=field)
        new = values.grid(field)
        assert new.windows == ref.windows and new.coverage == ref.coverage
        np.testing.assert_allclose(ref.cells.numpy(), new.cells.numpy(), atol=2.0e-3, rtol=0)


def test_copy_after_edit(r):
    model = ILM(reader=r)
    marks = alphabet()
    source = Folio(tuple(marks[:9]))
    packet = shared.Page(model, source)
    q = Folio(tuple(marks[5:]))
    y = packet.read(q)
    assert y.visual == model.read(q, source).visual and y.projection.text is None
    modified = packet.replace(0, marks[-1])
    assert packet.tape.fingerprint != modified.tape.fingerprint
    assert packet.prepared.table != modified.prepared.table
    with pytest.raises(ValueError):
        y.copy.apply(modified.tape)
    with pytest.raises(TypeError):
        packet.fields("one")
    with pytest.raises(ValueError):
        packet.fields([q])


def test_bad_inputs(r):
    with pytest.raises(ValueError):
        r._read(np.zeros((4, 33), "f"), np.zeros((4, 18), "f"), 1, True)
    with pytest.raises(ValueError):
        r._read(np.zeros((4, 32), "f"), np.zeros((5, 18), "f"), 1, True)
    with pytest.raises(ValueError):
        r._project(np.zeros((3, 257), "f"))
    with pytest.raises(ValueError):
        r.page(())
    with pytest.raises(ValueError):
        r.page((1,))
    with pytest.raises(ValueError):
        r.page(tuple(alphabet())).select("invalid")
    assert not r.eye.weights.flags.writeable
    assert r.eye.library.code.read_marks(None, 0, None, 0, 0, 0, None, 0, None, 0, 1) == 0
    assert r.eye.library.code.project_marks(None, 0, None, 0, 0, None, 0) == 0
