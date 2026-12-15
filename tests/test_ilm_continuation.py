from dataclasses import replace
import json
import pytest
from PIL import Image

from equisymbol.continuation import Continuation, History
from equisymbol import continue_ink as cli
from radial.ilm.language import Lens, Reply
from radial.stream_folio import Folio, Glyph
from radial.stream_written_page import square, reenter, boundary


def block():
    first = square(bytes(range(256)))
    ink = Glyph.from_image(Image.new("RGB", (11, 13), (121, 34, 56)))
    return History(Folio((first, ink, ink)), ("stamp", "lookup", 2, "field"))


def test_anonymous_breaks(tmp_path):
    h = block()
    for n in range(5):
        shown = h.through(n)
        assert len(shown.visual) == (0, 1, 1, 3, 3)[n]
        assert boundary(reenter(shown.visual, shown.boundaries)) == shown.boundaries
        dest = tmp_path / str(n)
        dest.mkdir()
        for name, body in shown.files().items():
            (dest / name).write_bytes(body)
        assert History.load(dest) == shown
    with pytest.raises(ValueError):
        h.through(True)
    (dest / "history.html").write_bytes(b"changed")
    with pytest.raises(ValueError):
        History.load(dest)


def test_grouping_changes_without_moving_pixels(tmp_path):
    for name, body in block().files().items():
        (tmp_path / name).write_bytes(body)
    path = tmp_path / "history.json"
    rec = json.loads(path.read_bytes())
    rec["events"][2:3] = [1, 1]
    path.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="event record changed"):
        History.load(tmp_path)


def test_opaque_edits():
    h = block()
    tile = replace(square(bytes([7]) * 256), text="Z", box=(1, 1, 17, 17))
    assert h.replace(0, tile).events == h.events
    assert h.replace(0, tile).visual.cells[0] == tile.anonymous()
    assert h.replace(0, h.visual.cells[1]).events[0] == 1
    assert h.replace(1, tile).events[2] == 2
    assert h.visual.cells[0] != tile.anonymous()
    for i in (-1, True, 3):
        with pytest.raises(ValueError):
            h.replace(i, tile)
    with pytest.raises(ValueError):
        History(Folio((tile,)), ("stamp",))


def test_bad_events():
    for events in (
        ("other", 2),
        (True, 2),
        ("stamp", 1, "stamp"),
        (3, 1),
        (1, 1),
        (0, 3),
        ("field",) * 2049,
    ):
        with pytest.raises(ValueError):
            History(block().visual, events)


class Recorder:
    """Fixture for inspecting the handoff, never a scored predictor."""

    def write(self, q, p, **options):
        self.seen = (q, p, options)
        return Reply(
            Folio((q.cells[0],)),
            Lens((None,)),
            "eos",
            (dict(action="lift", field="question", position=0),),
            trace=dict(weights="fixture", boundaries=dict(format="ink-events/1", events=[1])),
        )


def test_same_pixels_across_inputs():
    pen = Recorder()
    pipe = Continuation(pen)
    h = block()
    response = pipe.write("A", history=h, pictures_only=True)
    q, p, config = pen.seen
    assert p is None and config["project"] is False
    assert config["prefix"] == h.visual and config["boundaries"] == h.boundaries
    assert h.extend(response.reply).visual.cells[-1] == q.cells[0]
    assert response.reply.projection.text is None
    pipe.write(q, history=h, cache=False, maximum=55)
    assert pen.seen[0] == q and pen.seen[2]["cache"] is False
    with pytest.raises(ValueError):
        pipe.write(q, history=h, maximum=2045)


def test_reentry_without_text(monkeypatch, tmp_path):
    pen = Recorder()
    pipe = Continuation(pen)
    monkeypatch.setattr(cli, "chosen", lambda args: pipe)
    d = tmp_path / "saved"
    a = cli.run(
        cli.parser().parse_args(
            ["--writer", "shared", "--question", "AB", "--pictures-only", "--output", str(d)]
        )
    )
    assert "readings" not in a["suffix"]
    assert len(History.load(d).visual) == 1
    b = cli.run(
        cli.parser().parse_args(
            [
                "--writer",
                "shared",
                "--question-ink",
                str(d / "question.html"),
                "--history",
                str(d),
                "--edit",
                "0=火",
                "--pictures-only",
                "--output",
                str(tmp_path / "later"),
            ]
        )
    )
    assert b["prior"]["fingerprint"] != a["history"]
    assert b["question"] == a["question"]
    assert History.load(tmp_path / "later").events == (1, 1)
    assert "火" not in json.dumps(b, ensure_ascii=False)
