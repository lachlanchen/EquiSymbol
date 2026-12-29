"""Unrecognized and proposed letters stay separate, including across seams."""

from types import SimpleNamespace

import pytest
from PIL import Image

import ilm_client
from equisymbol.document_eye import notice, passage
from equisymbol.reading_session import _Fixed
from equisymbol.uncertain_page import Reply
from equisymbol.visible_reply import Carrier
from equisymbol.window_reader import windows
from equisymbol.window_system import Result
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph


def glyph(color):
    return Glyph.from_image(Image.new("RGBA", (7, 10), color))


def sample():
    q = Folio((glyph("red"),) * 4)
    paper = Folio(
        (glyph("grey"),) * 954 + (glyph("purple"),) * 8 + (glyph("green"),) * 298
    )
    working = Folio((glyph("blue"),) * len(paper))
    field = _Fixed(paper, working)
    reply = Reply(
        field.stream(954, 962),
        field.stream(954, 962, proposed=True),
        954,
        962,
        0.25,
        field,
    )
    views = windows(len(paper), len(q))
    assert views[0].end == 956 and len(views) == 2
    result = Result(reply, -1.0, 0.0, 0, 1, ((), ()), 0.75)
    return result, paper, q


def wire():
    result, paper, q = sample()
    model = SimpleNamespace(arm="joint", pin="0" * 64)
    model.system = SimpleNamespace(
        model=SimpleNamespace(
            prepare=lambda value: SimpleNamespace(working=SimpleNamespace(visual=q))
        )
    )

    def read(query, source):
        assert source == "page" and query.visual == q
        return result

    model.read = read
    engine = passage.Reader(model)
    from equisymbol.document_eye.room import Workspace

    ws = Workspace(SimpleNamespace(writer=None, about={}), passage=engine)
    assert ws.features()["passage"]
    result = ws.fresh("q", page="page", mode="passage")
    assert result["record"]["attention"]["above"] is False
    return result


def test_crossing_an_old_limit_in_two_representations():
    value = ilm_client._checked(wire())
    assert value.complete and value.summary()["range"] == [954, 962]
    assert value.summary()["attention"]["context"] == [304, 1260]
    for name, color in (("answer", "purple"), ("reading", "blue")):
        im = Folio.read(value.files[name + ".png"])
        assert len(im) == 8 and im.cells == (glyph(color),) * 8
        assert Carrier.receive(lexicon(), value.files[name + ".eqg"]).ink == im
    sheet = Folio.read(value.files["source.png"])
    assert len(sheet) == 1260 and sheet.cells[954:962] == (glyph("purple"),) * 8


@pytest.mark.parametrize(
    "key,bad",
    [
        ("above", True),
        ("index", 0),
        ("starts", [0, 1260]),
        ("windows", 3),
        ("score", float("inf")),
        ("context", [0, 1260]),
        ("group", True),
    ],
)
def test_cannot_relabel_weak_evidence(key, bad):
    msg = wire()
    msg["record"]["attention"][key] = bad
    with pytest.raises(ilm_client.ReadingError):
        ilm_client._checked(msg)


def test_short_route_keeps_its_limit():
    a, p, q = sample()
    with pytest.raises(ArithmeticError):
        notice.pack(a.proposal, {}, q, "quote", None, {})
    with pytest.raises(ValueError):
        notice.value("a" * 960)
    assert len(notice.value("a" * 4096, 4097)[1]) == 4096
    with pytest.raises(ValueError):
        notice.value("a" * 4097, 4097)


def test_long_route_needs_correct_view():
    a, p, q = sample()
    b = Result(
        a.proposal, a.score, a.cutoff, a.language, 0, a.rows, a.probability_empty
    )
    with pytest.raises(ValueError):
        passage.evidence(b, q)
