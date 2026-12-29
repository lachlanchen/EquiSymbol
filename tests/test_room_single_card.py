"""The application must pass the chosen page and the original question to the writer."""

from types import SimpleNamespace as Box

from PIL import Image
import pytest

from equisymbol.document_eye import room


class Model:
    about = {}
    writer = object()
    eye = object()
    frame = "ok"

    def ask(self, question, *, page, mode):
        key = room.pages.identity(page)
        body = {
            "mode": mode,
            "evidence": {"source": {"rgb": key}, "question": {"rgb": "Q"}},
            "written": {
                mode: {
                    "view": (
                        key if mode == "wide" and self.frame != "page" else "regions"
                    ),
                    "question": "Q" if self.frame != "question" else "other",
                }
            },
        }
        return Box(record=body, files={mode + "-written.eqg": b"packet"})


def make(monkeypatch):
    monkeypatch.setattr(
        room.conversation, "Conversation", lambda net: Box(reset=lambda: None)
    )
    pic = Image.new("RGB", (96, 125), "white")
    key = room.pages.identity(pic)
    book = Box(
        directory=dict(source_sha256="pdf"),
        identities=[key],
        page=lambda i: Box(picture=pic, key=key),
    )
    return room.Workspace(
        Model(),
        Box(
            books=Box(encoder=object()),
            volumes={"A": book},
            search=lambda *args: dict(results=[dict(book="A", page=1)]),
        ),
    )


@pytest.mark.parametrize("mode", ["wide", "guided"])
@pytest.mark.parametrize(
    "question,method", [("What?", "joint_typed"), ([5], "picture"), (b"png", "picture")]
)
def test_pass_single(monkeypatch, mode, question, method):
    app = make(monkeypatch)
    assert app.features()["semantic"]
    call = app.fresh(question, mode=mode, selection=dict(book=None))
    assert call["continuation"] is None
    assert call["record"]["citation"]["rank"]["method"] == method
    assert mode + "-written.eqg" in call["files"]
    with pytest.raises(ValueError):
        app.fresh(question, mode=mode)
    app.net.frame = "question"
    with pytest.raises(ArithmeticError, match="Question"):
        app.fresh(question, mode=mode, selection=dict(book="A", page=1))


def test_wrong_page(monkeypatch):
    app = make(monkeypatch)
    app.net.frame = "page"
    with pytest.raises(ArithmeticError, match="page"):
        app.fresh("What?", mode="wide", selection=dict(book="A", page=1))
    app.net.writer = None
    with pytest.raises(ValueError, match="companion"):
        app.fresh("What?", mode="guided", selection=dict(book="A", page=1))
