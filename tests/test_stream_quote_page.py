from dataclasses import replace
from types import SimpleNamespace
from hashlib import sha256
import pytest

from radial.stream_folio import Folio, Glyph
from radial.stream_edges import Edges
from radial.stream_exchange import dumps
from radial.stream_ink_sheet import unpack
from radial.stream_passage_pointer import lexicon
from radial.stream_visual_answer import output
from radial.stream_quote_page import Page, answer, transport, INTERVAL
from radial.quote_page import generate


@pytest.fixture(scope="module")
def joint():
    return lexicon()[1]


def ink(value):
    return Glyph(11, 14, bytes([123, 184, value, 177]) * 154, suggested="Z")


class Trial:
    arm = "native"

    def __init__(self, joint):
        self.joint = joint

    def predict(self, pairs, *, suppress, observe):
        ((q, p),) = pairs
        result = {}
        for omit in [False, True] if suppress else [False]:
            name = "native-suppressed" if omit else "native"
            prediction = 0 if omit else INTERVAL + 1
            evidence = SimpleNamespace(reading=[("X" * len(q), "Y" * len(p))], windows=[1], missing=[])
            observe(evidence, None, omit)
            result[name] = [output(self.joint, p, prediction, 0.6, 0.05, name)]
        return result


def test_no_spelling_required(joint):
    q = Page.prepare(Folio((ink(55),)))
    source = Page.prepare(Folio(tuple(ink(i) for i in range(6))), [0, 2, 4, 5])
    replies = answer(Trial(joint), q, source, compare=True)
    main = replies["native"]
    assert main.reading == "YY" and main.positions == (2, 4)
    assert main.marks.visual.strip_labels() == source.original.take([2, 4]).strip_labels()
    assert replies["native-suppressed"].positions == (0,)
    note = main.trace()
    assert note["anonymous"] == [0, 1] and note["source"] != note["original"]
    assert transport(joint, source, main.marks.edges, note) == main.marks.packet
    for field in (
        {"left": 2},
        {"coordinate": "wrong"},
        {"original_positions": [1, 4]},
        {"right": 1},
        {"original": "none"},
        {"surface": None},
        {"sha256": ""},
        {"cells": 1},
    ):
        with pytest.raises(ValueError):
            transport(joint, source, main.marks.edges, note | field)
    with pytest.raises(ValueError):
        transport(joint, Page.prepare(source.original), main.marks.edges, note)
    with pytest.raises(ValueError):
        answer(Trial(joint), q, replace(source, cells=source.cells.take([1, 0, 2, 3])))
    altered = bytearray(main.marks.edges)
    altered[-1] ^= 1
    with pytest.raises(ValueError):
        source.locate(bytes(altered))


def test_cell_order_and_endpoint_bounds():
    f = Folio((ink(1), ink(2)))
    for invalid in ([0, 0], [0, 2], [1, 0], [], [-1], [True]):
        with pytest.raises(ValueError):
            Page.prepare(f, invalid)
    for where in ((2, 1), (0, 3)):
        with pytest.raises(ValueError):
            Page.prepare(f).locate(Edges(*where).pack())


def test_opaque_document_and_question_round_trip(joint):
    first = Folio((ink(255), ink(198), ink(192), ink(118)))
    src = {"stream": dumps(joint.encode(first))}
    files, result = generate(Trial(joint), {"text": "where?"}, src, compare=True)
    assert {k: sha256(v).hexdigest() for k, v in files.items()} == result["files"]
    assert result["views"]["native"]["estimates"]["answer"] == "YY"
    assert unpack(files["answer.html"]).strip_labels() == first.take([1, 2]).strip_labels()
    files2, _ = generate(
        Trial(joint), {"stream": files["question.html"]}, {"stream": files["source.eqg"]}
    )
    assert files2["answer.eqg"] == files["answer.eqg"]
