"""Single-core integration of typed, pure picture, and novel shapes."""

from base64 import b64decode
from dataclasses import replace
from types import SimpleNamespace
import pytest
from radial.stream_selection_base import lexicon
from radial.stream_interval_asset import load, Page, predict
from radial.stream_quote_desk import select
from radial.stream_ink_sheet import unpack
from radial.stream_folio import Folio, Glyph
from radial.stream_edges import Edges


def test_labels_and_target_reading_cannot_change_selection():
    reader = load()
    _, joint = lexicon()
    typed = joint.alphabet.spelling.render
    q = typed(b"Where does the river flow?")
    p = typed(b"The river flows into the sea.")
    first, doc = predict(reader, Page.prepare(q), Page.prepare(p))

    def invented(source):
        return Folio(tuple(replace(g, text="x", suggested=None) for g in source.cells))

    other, description = predict(reader, Page.prepare(invented(q)), Page.prepare(invented(p)))
    assert first == other and doc == description
    assert not any(g.text or g.suggested for g in first.visual.cells)
    desk = SimpleNamespace(source_readers={"glyphs": reader}, agent=SimpleNamespace(joint=joint))
    received = select(desk, "glyphs", q, p, {})
    assert received["selection"] == doc and not received["spelling"]
    assert b64decode(received["edges"]) == first.edges
    assert unpack(b64decode(received["answer"]["html"])) == first.visual
    with pytest.raises(ValueError):
        select(desk, "glyphs", q, p, {}, compare=True)


def test_anonymous_singleton_reenters_source():
    reader = load()
    q = Folio((Glyph(4, 7, bytes(range(112))),))
    p = Folio((Glyph(6, 6, bytes(range(144))),))
    answer, trace = predict(reader, Page.prepare(q), Page.prepare(p))
    assert trace["score"] == 1.0 and answer.visual == p
    assert Edges.receive(answer.edges)[0].subset(p) == p
    assert reader.select(q, answer.visual, raw=True) == answer
