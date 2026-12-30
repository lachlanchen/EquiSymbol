"""Physical order, document boundaries and the paired training intervention."""

import math

import numpy as np
import pytest
import torch

from equisymbol.visual_terms import paint, measure, stamp, key
from equisymbol.paper_index import Index, rank
from equisymbol.paper_routes import Predictor, objective
from research.scientific_reading import prepare, train
from radial.stream_folio import Folio, Glyph
from radial.ilm.paper import BookInput


def ink(text):
    return measure(paint(text))


def test_unknown_glyph_and_names():
    fresh = Glyph(1, 2, b"76543210", text="M", suggested="a")
    alternate = Glyph(2, 1, b"76543210", text="a")
    assert key(fresh) != key(alternate)
    assert key(fresh) == key(fresh.anonymous())
    assert key(fresh) != key(paint("M").cells[0])
    idx = Index([0, 1], [measure(Folio((fresh,))), measure(Folio((alternate,)))])
    assert idx.bm25(measure(Folio((alternate.anonymous(),))))[0].field == 1
    msg = "How fast?  勉 𑑆"
    assert stamp(paint(msg)) == stamp(BookInput("trained").stream(msg).blind().visual)


def test_runs_are_local_and_ordered():
    doc = ink("A hot spring 2017!")
    assert doc.words == ink("a HOT,spring (2017)").words and doc.n == 4
    assert doc.capitals == 1 and doc.numbers == 4 and doc.punctuation == 1
    assert doc.pairs != ink("A spring hot 2017").pairs
    assert doc.grams == ink("A spring hot 2017").grams


def test_bm25_and_missing():
    index = Index([0, 1, 2, 2], [ink("a a"), None, ink("a c"), ink("d d")])
    result = index.bm25(ink("a a"))
    assert [r.location for r in result] == [0, 2]
    assert result[0].score == pytest.approx(2 * math.log(4 / 2.5) * 4.4 / 3.2)
    assert index.bm25(None) == ()
    assert not index.compare(None).any()
    assert index.compare(ink("c")).shape == (4, 40)
    assert [
        r.field for r in rank([0.0, 4.0, 0.1, 0.1], [0, 1, 2, 2], [1, 0, 1, 1])
    ] == [2, 0]
    assert [
        r.location for r in rank([0.5, 4.0, 0.1, 0.5], [0, 1, 2, 2], [1, 0, 1, 1])
    ] == [0, 3]
    with pytest.raises(ValueError):
        rank([float("nan")], [0], [True])
    with pytest.raises(ValueError):
        Index([2, 1], [None, None])


def test_normalize_fields_then_chunks():
    np.testing.assert_allclose(
        prepare.interests({0, 2}, [0, 0, 1, 2]), [0.25, 0.25, 0, 0.5]
    )
    with pytest.raises(ValueError):
        prepare.interests({3}, [0, 0, 1])
    assert prepare.displacement([{1}, {1}, {2}, {1}]) == [2, 2, 3, 2]
    assert prepare.displacement([{1}, {1}]) == [0, 1]


def data():
    return prepare.build(
        [
            dict(
                locations=[
                    [0, 0, "The summer."],
                    [1, 0, "The winter."],
                    [2, 0, "In May."],
                ],
                questions=[
                    dict(body="When?", sites=[2]),
                    dict(body="Is it hot?", sites=[0]),
                    dict(body="Why?", sites=[]),
                ],
            ),
            dict(
                locations=[[0, 0, "Large birds migrate."], [1, 0, "It grows."]],
                questions=[dict(body="Who migrates?", sites=[0])],
            ),
        ]
    )


def test_table_pads_are_inert():
    rows, stat, digest = data()
    assert (
        stat["available_swap"] == 2
        and stat["no_swap"] == 1
        and stat["unavailable"] == 1
    )
    t = train.Table(rows, "cpu")
    pair, q, field, valid, labs, swaps = t.take(np.array([2, 0]))
    assert labs.tolist() == [[1, 0, 0], [0, 0, 1]]
    assert swaps.tolist() == [[1, 0, 0], [1, 0, 0]]
    assert valid.tolist() == [[True, True, False], [True, True, True]]
    x = Predictor(True)
    teacher = Predictor(True).paper
    v, z = objective(x, pair, q, field, valid, labs, teacher, swaps)
    v.backward()
    assert all(t.grad is None for t in teacher.parameters())
    assert all(t.grad is not None for t in x.parameters())
    pair[0, 2] += 5.0
    field[0, 2] += 5.0
    assert torch.allclose(
        v, objective(x, pair, q, field, valid, labs, teacher, swaps)[0]
    )


def test_exact_contrast(monkeypatch):
    monkeypatch.setattr(train, "EPOCHS", 2)
    table = train.Table(data()[0], "cpu")
    results = [
        train.fit(table, mode)[1] for mode in ("match", "joint", "predict", "displaced")
    ]
    for k in ("baseline", "order", "visits"):
        assert len({z[k] for z in results}) == 1
    assert len({z["initial"] for z in results[1:]}) == 1
    assert results[1]["curve"][0]["loss"] == results[2]["curve"][0]["loss"]
    assert results[2]["curve"][0]["alignment"] != results[3]["curve"][0]["alignment"]
    assert not results[0]["finish"]


def test_inspection_after_fit(monkeypatch):
    monkeypatch.setattr(train, "EPOCHS", 3)
    table = train.Table(data()[0], "cpu")
    first = train.fit(table, "predict")[0]
    models = []
    other = train.fit(table, "predict", after_fit=models.append)[0]
    assert len(models) == 1 and all(not p.requires_grad for p in models[0].parameters())
    assert all(
        torch.equal(a, b)
        for a, b in zip(first.parameters(), other.parameters(), strict=True)
    )
    assert any(
        not torch.equal(a, b)
        for a, b in zip(models[0].parameters(), other.paper.parameters(), strict=True)
    )
