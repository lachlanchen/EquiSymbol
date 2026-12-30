"""New glyph formats stay lossless. Each question gets only one call per distinct first cut."""

from collections import Counter

import pytest
import torch
from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph, Folio
from equisymbol import article
from equisymbol.visible_reply import Carrier
from research.scientific_reading import infer as study


def test_article_input():
    p = article.capture("Mark?")
    assert p.cuts is None and p.original == p.visual
    pkt = Carrier.make(lexicon(), p.visual).payload
    assert article.capture(pkt).visual == p.visual
    x = Folio((Glyph(1, 1, b"ABCD"),))
    k = Carrier.make(lexicon(), x)
    assert k.unidentified and article.capture(k.payload).visual == x
    with pytest.raises(ValueError):
        article.capture("x" * 257, limit=256)
    with pytest.raises(ValueError):
        article.capture(b"camera")


def test_field_candidates():
    w = article.capture("Wind.")
    d = article.Document.collect(
        [(0, "Four"), (1, w.visual), (1, "Wind Wind"), (2, "Water")]
    )
    assert [z.field for z in d.find(w.visual)] == [1, 0, 2]
    src = article.Document([0, 2], [w, None])
    assert len(src.find("Unknown")) == 1
    with pytest.raises(ValueError):
        src.read(None, article.search.Candidate(2, 1, 0.5), w)
    assert study.rotated([None, "a", "a", "b", "b", None]) == [None, 3, 3, 1, 1, None]
    assert study.rotated(["a", "a"]) == [None, None]


def test_atom_rotation_and_once_per_answer(monkeypatch):
    called = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def call(net, doc, first, query, save):
        assert isinstance(doc.sources[first.location].visual, Folio)
        called.append((first.location, article.visual.stamp(query.visual)))
        return {}

    monkeypatch.setattr(study, "ask", call)
    fixture = dict(
        id="d",
        fields=3,
        locations=[
            [0, 0, "Forest"],
            [1, 0, "Wildfires and water shortages."],
            [2, 0, "Grasslands"],
        ],
        questions=[
            dict(key=i, at=i, body=x) for i, x in enumerate(["Water?", "Forest?"])
        ],
    )
    out = study.evaluate(
        fixture,
        None,
        dict.fromkeys(study.s.READERS),
        False,
        None,
        study.c.digest,
        Counter(),
    )
    a, b = out["queries"]
    assert (a["other"], b["other"]) == (1, 0)
    assert [v for v, _ in called] == [1, 0]
    assert all(x[0]["field"] == 1 for x in a["rank"].values())


def test_missing_pictures_leave_no_transcript(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    class Blank:
        def supports(self, x):
            return False

    z = study.observe("A?", None, True, Blank(), None, 256, Counter())
    assert z == (None, dict(marks=2, failure="print"))
