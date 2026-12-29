"""Transmission checks with a small random drawing model."""

import pytest

from equisymbol.document_eye import shape_reply as sr
from equisymbol.reading_on import pigment
import test_reading_on_live as live_fixture


@pytest.fixture(scope="module")
def model():
    return pigment.Reader(live_fixture.rig.__wrapped__())


def test_report_and_glyph_source(model):
    result = model.read("山水火木", "火", limit=5)
    response = sr.checked(result)
    assert response.record["hashes"] == response.record["sha256"]
    assert response.record["format"] == "EquiSymbol/NativeReply/1"
    assert "reading.json" not in response.files
    assert sr.field(response.files["source.eqg"]) == result.files["source.eqg"]
    assert sr.field(response.files["source.png"]).mode == "RGB"
    result.files["source.eqg"] = b""
    with pytest.raises(ArithmeticError):
        sr.checked(result)


def test_changed_mark_and_stop(model):
    result = model.read("木水山水木水火", "水山", limit=4)
    t = result.report["trace"]
    assert len(t) > 1
    t[0]["image"] = "wrong"
    with pytest.raises(ArithmeticError):
        sr.checked(result)
    t.pop()
    with pytest.raises(ArithmeticError):
        sr.checked(result)


def test_different_field(model):
    out = model.read("山水火木火木", "水", limit=5)
    assert len(out.report["trace"]) > 1
    out.report["trace"][0].update(
        op="jump", field="question", index=7, box=[0, 1, 32, 33]
    )
    with pytest.raises(ArithmeticError):
        sr.checked(out)


def test_require_short_source():
    for blob in (None, b"%PDF-1.4"):
        with pytest.raises(ValueError):
            sr.field(blob)


def test_closed_workspace(model):
    from types import SimpleNamespace
    from equisymbol.document_eye import room
    import ilm_client as client

    wk = room.Workspace(
        SimpleNamespace(writer=None, about=dict(modes=["extract"])),
        composed=sr.Writer(model),
    )
    assert wk.features()["compose"]
    data = wk.fresh("火木", page="山水火木山水", mode="compose")
    r = client._checked(data)
    assert r.record["stop"] == r.stop
    assert (
        r.glyphs == r.files["answer.eqg"]
        and r.text is None
        and not data["continuation"]
    )
    both = client._checked(
        wk.fresh(r.files["question.eqg"], page=r.files["source.eqg"], mode="compose")
    )
    assert both.glyphs == r.glyphs and both.stop == r.stop
    data["record"]["length"] += 1
    with pytest.raises(client.ReadingError):
        client._checked(data)
    with pytest.raises(ValueError):
        wk.fresh("火", page="山", mode="compose", selection={"page": 1})
