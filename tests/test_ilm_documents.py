"""Public Document contracts, labels, cached changes and archived heads."""

from hashlib import sha256
import numpy as np
import pytest

import equisymbol as eq


def tile(i):
    return eq.Glyph(4, 4, bytes([i, 0, 0, 255]) * 16)


@pytest.fixture(scope="module")
def model():
    return eq.shared_reader()


@pytest.mark.parametrize("name", ["effect", "detached"])
def test_uncached_span(name):
    doc = eq.Document("The bridge spans ", tile(4), ". 石桥。", model=eq.shared_reader(name))
    questions = ("What spans the river?", "桥？")
    for q in questions:
        first = doc.read(q)
        second = eq.reader(name).read(q, doc.tape)
        assert (
            first.visual == second.visual and first.copy == second.copy and first.score == second.score
        )
        assert first.copy.apply(doc.tape).visual == first.visual
    field = doc.fields(questions)
    assert field.whole.shape == (2, len(doc.tape), 64)
    assert np.isfinite(field.whole).all()
    with pytest.raises((ValueError, TypeError)):
        doc.fields("a question")


def test_edit_invalidates(model):
    doc = eq.Document("A", tile(9), "水", model=model)
    r = doc.regions([(0, 1), (1, 2), (2, 3)])
    order = r.rank("水")
    answer = doc.quote(1, 2)
    assert answer.visual.cells == (tile(9),) and answer.projection.text is None
    assert doc.read("Which?").copy
    new = doc.replace(1, tile(4))
    assert new._page is not doc._page
    with pytest.raises(ValueError):
        order.reply(new.tape)
    with pytest.raises(ValueError):
        answer.copy.apply(new.tape)
    assert order.reply(doc.tape).visual == r.read("水").visual
    assert new.quote(1, 2).visual.cells == (tile(4),)


def test_custom_reader_and_invalid_arguments():
    doc = eq.Document("snow", model=eq.ILM())
    with pytest.raises(ValueError):
        doc.fields(["Q", "A"])
    with pytest.raises(ValueError):
        eq.shared_reader("missing")
    with pytest.raises(TypeError):
        eq.shared_reader(reader=None)
    with pytest.raises(TypeError):
        eq.Document("a", model=object())
    with pytest.raises(ValueError):
        doc.regions([(1, 3), (2, 4)])
    with pytest.raises(TypeError):
        doc.regions([(1, 3)], ranker=object())


def test_listwise_export(tmp_path):
    page = eq.Document(eq.Folio((tile(1), tile(2))), model=eq.ILM())
    options = ((0, 1), (1, 2))
    samples = [(page, tile(1 + i), options, i) for i in (0, 1)]
    head, info = eq.fit_regions(iter(samples))
    assert info["objective"] < info["initial"]
    path = tmp_path / "head.json"
    pin = eq.export_ranker(head, path)
    assert pin == sha256(path.read_bytes()).hexdigest()
    restored = eq.Ranker.load(path, pin)
    assert head == restored
    for _, q, _, winner in samples:
        a = page.regions(options, ranker=restored).read(q)
        assert a.visual.cells == (q,) and a.origin[0]["position"] == winner
    with pytest.raises(FileExistsError):
        eq.export_ranker(head, path)
    with pytest.raises(ValueError):
        eq.Ranker.load(path, "1" * 64)
    with pytest.raises(ValueError):
        eq.fit_regions([])
    for case in (True, 2, -1):
        with pytest.raises(ValueError):
            eq.fit_regions([(page, tile(1), options, case)])
