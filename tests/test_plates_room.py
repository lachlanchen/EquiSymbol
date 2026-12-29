"""Exercise serving without access to a private scan or reading key."""

import json
from types import SimpleNamespace as Box

import pytest
from PIL import Image

from equisymbol.document_eye import book_plates as bp, history, room


class Optical:
    def read(self, question):
        return dict(
            nominated="x" if question == "x" else None,
            rgb=history.ink.visual_hash(history.picture(question)),
        )


class Table:
    def rank(self, request, edition):
        if request["nominated"]:
            return dict(status="ready", answer=dict(edition=edition or "a", page=9))
        return dict(status="unclear_question", answer=None)

    def issue(self, camera, sources, request, selection):
        return Image.new("L", (31, 17), 122), room.runtime.Envelope(
            dict(format=bp.FORMAT, request=request, selection=selection),
            {"history.eqg": b"packet"},
        )


@pytest.fixture
def client():
    history = bp.Desk(
        Optical(),
        Table(),
        None,
        None,
        {k: dict(id=k, name="Volume " + k, count=10) for k in "ab"},
        dict(preview=False),
    )
    return room.Workspace(Box(writer=None, about={}), plates=history)


def test_edition_scope_and_png_ownership(client):
    assert len(client.features()["editions"]) == 2
    for edition in [None, "a", "b"]:
        result = client.fresh("x", mode="plates", selection={"edition": edition})
        citation = result["record"]["citation"]
        assert (citation["number"], citation["book"]) == (
            9,
            "Volume " + (edition or "a"),
        )
        assert set(result["files"]) == {"original.png", "question.png", "history.eqg"}
        assert set(result["record"]["sha256"]) == set(result["files"])
        assert result["continuation"] is None


def test_refusal_never_has_a_page_or_candidate_drawing(client):
    result = client.fresh("no idea", mode="plates")
    assert result["record"]["citation"] is None
    assert result["record"]["selection"]["answer"] is None
    assert list(result["files"]) == ["question.png"]
    for scope in ["x", {"edition": "x"}, {"book": "a"}, {"edition": []}, {"page": 7}]:
        with pytest.raises(ValueError):
            client.fresh("x", mode="plates", selection=scope)
    with pytest.raises(ValueError):
        client.fresh("x", mode="plates", page=b"png")
    view = client.plates.locate("x")
    view.selection["answer"]["page"] = 7
    with pytest.raises(ValueError, match="selection changed"):
        client.plates.issue(view)


def test_authenticated_file_and_research_only(tmp_path, monkeypatch):
    monkeypatch.setattr(bp, "RELEASE", tmp_path)

    def keep(stage, **extra):
        path = tmp_path / (stage + ".json")
        data = json.dumps(dict(stage=stage, **extra)).encode()
        path.write_bytes(data)
        return bp.pages.sha(data)

    directory = keep("directory", review="one", pdf=dict.fromkeys(bp.EDITIONS))
    emit = keep("emit", review="one", directory=directory, fit=keep("fit"))
    result = keep(
        "result",
        decision=dict(course=None, role=False, experimental_only=True),
        seal=keep("seal", emit=emit),
    )
    pin = keep("recount", verified=True, result=result)
    with pytest.raises(ValueError, match="Unqualified"):
        bp.plan(pin)
    assert bp.plan(pin, preview=True)[0] == "pair"
    keep("fit", secret=42)
    with pytest.raises(ValueError, match="Unverified"):
        bp.plan(pin, preview=True)


def test_refuse_changed_document(tmp_path):
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"wrong source")
    obj = Box(pdf=pdf, original="expected")
    with pytest.raises(ValueError, match="changed source"):
        bp._documents([obj], dict.fromkeys(bp.EDITIONS, "expected"))
