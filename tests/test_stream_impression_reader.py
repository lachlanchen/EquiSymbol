from dataclasses import replace
import numpy as np
from PIL import Image
import pytest
from radial import stream_glance_cpu as fast
from radial import stream_impression_reader as reader
from radial.stream_folio import Glyph, Folio


class Fixture:
    def observe(self, q, p):
        ids = {}
        saved = []
        for g in q.cells + p.cells:
            key = fast.key(g)
            if key not in ids:
                ids[key] = len(ids)
                saved.append([g.rgba[0] / 255] * 256)
        index = np.asarray([ids[fast.key(g)] for g in q.cells + p.cells], np.int32)
        return fast.Observation(np.array(saved, "f"), index, len(q), fast.layout(index, len(q)))

    def logits(self, obs):
        values = np.zeros((len(obs.index) - obs.query, 96), "f")
        values[0, 1] = 10.0
        return values


def actual():
    g = Glyph.from_image(
        Image.new("L", (14, 14), 0), box=(0, 0, 14, 14), method="ink", suggested="z", confidence=0.5
    )
    return Folio((g, replace(g, confidence=0.25), replace(g, confidence=None)))


def white(c):
    return Glyph.from_image(Image.new("L", (14, 14), 255))


def test_ink_separate():
    page = reader.prepare(actual(), white)
    question = Folio((white(0),) * 2)
    result = reader.features(Fixture(), question, page)
    assert page.chance == (0.5, 0.25, 0.0)
    assert result.average.pictures[:, 0].tolist() == [1.0, 1.0, 0.5, 0.25, 0.0]
    assert list(result.view("colours").margins[2:, 8]) == [1.0, 1.0, 1.0]
    assert list(result.view("marginal").margins[2:, 8]) == [0.5, 0.25, 0.0]
    assert result.view("marginal").margins[0, 10] == 0.125
    assert not np.any(result.view("erased").margins[:, 8:])
    assert not np.any(result.view("erased").pictures[:2])
    assert np.array_equal(result.average.pictures[2:], result.view("erased").pictures[2:])
    model = reader.Reader(Fixture())
    for mode in reader.METHODS:
        z = model.select(question, page, mode)
        assert z.start == 0 and z.stop == 2
        assert z.pictures == Folio(actual().cells[:2]).strip_labels()
        assert z.pictures != Folio(page.reprint.cells[:2])
    with pytest.raises(ValueError):
        model.select(question, page, "invalid")


def test_unknown():
    page = reader.prepare(actual(), lambda c: None)
    assert page.reprint == page.source and page.chance == (0.0, 0.0, 0.0)
    page = reader.from_ink(actual())
    assert page.reprint == page.source and page.chance == (0.0, 0.0, 0.0)
    assert all(g.suggested is None and g.text is None for g in page.source.cells)
    with pytest.raises(ValueError):
        reader.Page(page.source, page.reprint, (0, 0, 1.1))


def test_shaping():
    form = reader.render()
    assert form("張") and form("A") and form(" ")
    assert form(None) is None and form("abc") is None and form("\0") is None
    page = reader.prepare(actual(), form)
    q = Folio((form("z"),))
    assert reader.features(Fixture(), q, page).average.margins[0, 8] == 0.625
