"""Visual workspace invariants with no learned weights or network service."""

from base64 import b64decode
from types import SimpleNamespace

from PIL import Image
import pytest

from equisymbol import visual_workspace as w
from equisymbol.reading_session import Layer, _Fixed
from equisymbol.phrases import Page as Base, View
from radial.stream_folio import Folio, Glyph, png


def pattern(tone):
    image = Image.new("L", (28, 32), "white")
    for i in range(2, 18):
        image.putpixel((i, 2 * i % 31), tone)
    return image


class Page(Base):
    def ask(self, question):
        return dict(
            original=self.slice(1, 2, original=True),
            visual=self.slice(1, 2),
            start=1,
            end=2,
            probability=0.7,
            status="ok",
            stop="interval",
        )


class Reader:
    device = "cpu"
    language = None
    calls = 0

    def open(self, source):
        self.calls += 1
        return Page(self, "marks", None, View(Layer(_Fixed(source, source))))

    def inventory(self):
        return dict(parameters=0)


def stream():
    return Folio(tuple(Glyph.from_image(pattern(i)) for i in range(10, 60, 10)))


def setup():
    session = w.Workspace(Reader(), "untrained", kind="test")
    source = dict(frames=list(map(w.encoded, stream().pages(limit=2))))
    opened = session.submit(dict(op="open", source=source))
    return session, opened


def test_edits_keep_original_marks_and_stale_operations_fail():
    session, original = setup()
    question = dict(op="read", question=dict(text="!"), pictures_only=True)
    out = session.submit(dict(**question, revision=original["revision"]))
    field = original["page"][0]
    assert field["working"] == field["observed"]
    assert "spelling" not in out["reply"]
    put = dict(mark=w.encoded(png(pattern(165))))
    update = dict(at=1, put=put)

    def change(state, *changes):
        return session.submit(dict(op="edit", revision=state["revision"], edits=list(changes)))

    with pytest.raises(ValueError):
        change(original, update, update)
    with pytest.raises(ValueError):
        change(original, update, {"at": 7, "put": None})
    assert session.submit(dict(**question, revision=original["revision"]))["reply"] == out["reply"]
    changed = change(original, update)
    again = session.submit(dict(**question, revision=changed["revision"]))
    assert again["reply"]["source"] == out["reply"]["source"]
    assert again["reply"]["answer"] != out["reply"]["answer"]
    frames = again["reply"]["answer"]["frames"]
    actual = Folio.join(b64decode(again["files"][f]["data"]) for f in frames)
    assert actual.cells == (Glyph.from_image(pattern(165)),)
    enlarged = session.submit(dict(op="inspect", at=1, revision=changed["revision"]))
    assert enlarged["working"]["digest"] == actual.cells[0].digest
    assert enlarged["observed"]["digest"] == stream().cells[1].digest
    with pytest.raises(ValueError):
        change(original, dict(at=0, put=put))
    restored = change(changed, dict(at=1, put=None))
    assert restored["page"] == original["page"]
    assert restored["changes"] == []
    assert session.model.calls == 1
    assert session.submit(dict(op="close", revision=restored["revision"]))["closed"]
    assert session.state is None
    with pytest.raises(ValueError):
        session.submit(dict(**question, revision=restored["revision"]))


@pytest.mark.parametrize(
    "item",
    [
        dict(tokens=[True]),
        dict(text=""),
        dict(mark="/tmp/path.png"),
        dict(frames=[]),
        dict(text="A", image="a"),
        dict(image=w.encoded(b"GIF89a")),
        dict(tokens=[-1]),
        dict(frames=[w.encoded(png(pattern(128)))]),
    ],
)
def test_strict_input(item):
    with pytest.raises((OSError, ValueError)):
        w.part(item)


def test_actions_require_model_support():
    session, original = setup()
    with pytest.raises(ValueError, match="no masked"):
        session.submit(dict(op="fill", revision=original["revision"], sites=[1]))
    session.model.language = SimpleNamespace(complete=lambda *a, **k: None)
    # Capability is determined once when opening the model.
    assert not session.submit(dict(op="model"))["can_fill"]
    with pytest.raises(ValueError):
        session.submit(dict(op="inspect", revision=original["revision"], at=True))
