"""Exercise the delivery boundary using synthetic marks. No learned state."""

from types import SimpleNamespace
import numpy as np
import json
from io import BytesIO
import pytest
from PIL import Image
from equisymbol.document_eye import room, question_series
from equisymbol import follow_page as app
from equisymbol.turn_reader import Answer, Step
from equisymbol.reading_session import _Fixed
from equisymbol.visual_dialogue.print_run import recover
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio
import ilm_client as cli


def glyphs(s):
    return Folio.typed(s, lexicon().alphabet.spelling.tiles).strip_labels()


class Fixture:
    def __init__(self, *, word=False):
        self.word = word
        self.engine = SimpleNamespace(mode="words")
        self.reset()

    def reset(self):
        self.step = 0

    def open(self, source):
        tape = glyphs(source) if isinstance(source, str) else source
        self.field = _Fixed(tape, tape)
        return self

    def probe(self):
        n = len(self.field)
        return np.full(n, 1 / n)

    def ask(self, q):
        if q == "bad":
            raise ValueError("Invalid fixture")
        raw = glyphs(q)
        both = glyphs("q " + q) if self.step else raw
        obs = SimpleNamespace(original=self.field, windows=(0,), question=both)
        self.step += 1
        if self.word:
            cut = glyphs("No")
            a = Answer(cut, cut, 0, None, None, None, 0.61, 0.73)
        else:
            cut = self.field.stream(1, 3)
            a = Answer(cut, cut, None, 1, 3, None, 0.37, None)
        return Step(
            a,
            len(raw),
            len(both),
            self.step,
            self.step > 1,
            self.probe(),
            None,
            (),
            obs,
        )


def language():
    return next(iter(app.RELEASES))


def test_source_is_exact_and_html_is_inert(tmp_path):
    path = tmp_path / "checked"
    rows = app.run(
        Fixture(),
        language(),
        "&ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        ["<a>", "still?"],
        out=path,
    )
    assert "&lt;a&gt;" in (path / "index.html").read_text()
    view = (path / "index.html").read_text()
    assert view.count("<rect ") == 4 and view.count('class="locate"') == 2
    assert "001/question.eqg" in view and "query-capture" not in view
    with Image.open(path / "page.png") as paper:
        assert f'viewBox="0 0 {paper.width} {paper.height}"' in view
    for a, b, c, d in rows[0]["evidence"]["boxes"]:
        assert f'<rect x="{a}" y="{b}" width="{c-a}" height="{d-b}"/>' in view
    assert rows[0]["answer"]["text"] == "AB" and rows[1]["previous"]
    with Image.open(path / "002" / "source.png") as im:
        assert recover(im, rows[1]["source"]["boxes"]) == glyphs("AB")
    doc = json.loads((path / "read.json").read_text())
    assert doc["turns"] == rows
    with pytest.raises(FileExistsError):
        app.run(Fixture(), language(), "BCD", ["?"], out=path)
    with pytest.raises(ValueError):
        app.run(Fixture(), language(), "ABC", ["hello", "bad"], out=tmp_path / "abort")
    assert not (tmp_path / "abort").exists()


def test_unknown_crop_stays_lossless(tmp_path):
    from radial.stream_folio import Glyph

    sign = Glyph.from_image(Image.new("RGBA", (11, 19), (33, 66, 90, 127)))
    folio = Folio((glyphs("X").cells[0], sign, glyphs("Z").cells[0]))
    tape = app.Carrier.make(lexicon(), folio).payload
    item = app.Book(Fixture(), language(), tape).ask("Where?")
    assert (
        item.record["answer"]["text"] is None
        and item.record["answer"]["unidentified"] == 1
    )
    with Image.open(BytesIO(item.files["answer.png"])) as im:
        assert recover(im, item.record["answer"]["boxes"]) == Folio(folio.cells[1:])


def test_new_document_clears_history_and_a_bad_turn_does_not_advance():
    book = app.Book(Fixture(), language(), "page")
    one = book.ask("one")
    assert not one.record["previous"]
    assert book.ask("two").record["previous"]
    with pytest.raises(ValueError):
        book.ask("bad")
    assert book.ask("three").record["number"] == 1
    for item in [[], [True], [-1], [], ["one"], "   "]:
        with pytest.raises(ValueError):
            app.value(item, 16)


@pytest.mark.parametrize("word", [False, True])
def test_cpu_session_and_client_validate_all_the_evidence(word):
    native = question_series.Native(Fixture(word=word), language())
    work = room.Workspace(SimpleNamespace(writer=None), study=native)
    raw = work.fresh("Why?", mode="study", page="XYZ")
    first = cli._checked(raw)
    assert bool(first.record["reading"]["evidence"]) != word
    assert first.text == ("No" if word else "YZ")
    item = work.follow("Which?", raw["continuation"])
    assert item["continuation"] != raw["continuation"]
    second = cli._checked(item)
    assert second.summary()["previous"]
    assert first.record["page"] == second.record["page"]
    item["record"]["reading"]["evidence"] = None if not word else {"start": 1}
    with pytest.raises(cli.ReadingError):
        cli._checked(item)
    work.clear()
    assert native.session is None and work.ticket is None


def test_unavailable_reader_does_not_receive_a_page():
    work = room.Workspace(SimpleNamespace(writer=None))
    with pytest.raises(ValueError):
        work.fresh("Hi", mode="study", page="XYZ")


@pytest.mark.parametrize("cpu", [True, False])
def test_workstation_profile(cpu):
    args = ["--cpu"] if cpu else []
    same = room.options(args + ["--all"])
    expected = room.options(
        args
        + [
            "--study",
            app.DEFAULT,
            "--workspace",
            "--passages",
            "--support",
            "--camera",
            "--receipts",
            "--papers",
        ]
    )
    assert same.all and not expected.all
    vars(same).pop("all")
    vars(expected).pop("all")
    assert vars(same) == vars(expected)
    assert same.semantic != cpu and same.receipts and same.highlight and same.compose
    assert room.options(["--all", "--study", language()]).study == language()


def test_suggested_citation_separate_from_reply():
    native = question_series.Native(Fixture(word=True), "cited")
    work = room.Workspace(SimpleNamespace(writer=None), study=native)
    out = work.fresh("Was it right?", mode="study", page="She was wrong")
    accepted = cli._checked(out)
    assert accepted.text == "No"
    info = accepted.record["reading"]
    assert info["action"] == "learned" and info["evidence"] is None
    assert info["support"]["stream"]["text"] == "She was wrong"
    assert accepted.files["support.eqg"] == accepted.files["page.eqg"]
    out["record"]["reading"]["support"]["start"] = 1
    with pytest.raises(cli.ReadingError):
        cli._checked(out)


def test_conversation_command_uses_images_without_losing_the_turn_order(monkeypatch):
    from pathlib import Path

    rounds = []

    def turn(q, *a, **kw):
        rounds.append(q)
        return SimpleNamespace(summary=lambda: {}, complete=True)

    monkeypatch.setattr(
        cli, "Reader", lambda *a: SimpleNamespace(ask=turn, follow=turn)
    )
    base = ["--mode", "study", "--document", "paper.png", "Where?"]
    assert (
        cli.main(
            base
            + [
                "--follow-file",
                "why.png",
                "--follow",
                "When?",
                "--follow-file",
                "what.eqg",
            ]
        )
        == 0
    )
    assert rounds == ["Where?", Path("why.png"), "When?", Path("what.eqg")]
    rounds.clear()
    assert cli.main(base) == 0 and rounds == ["Where?"]


def test_pictured_question_keeps_its_own_capture(monkeypatch):
    monkeypatch.setitem(app.RELEASES, "printed", "f" * 64)
    from equisymbol.stream_camera import Observation

    class Picture(Fixture):
        def ask(self, q):
            text = glyphs("who")
            self.last_picture = Observation(
                photo, glyphs("Who"), text, tuple(tuple(x) for x in boxes), ()
            )
            return super().ask("who")

    photo, boxes = app.print_run.proof(glyphs("Who"))
    net = question_series.Native(Picture(), "printed")
    desk = room.Workspace(SimpleNamespace(writer=None), study=net)
    reply = desk.fresh(app.png(photo), mode="study", page="you")
    got = cli._checked(reply)
    assert got.record["reading"]["capture"]["text"] == "Who"
    assert got.record["reading"]["question"]["text"] == "who"
    assert app.value(got.files["query-capture.eqg"], 256)[1] == glyphs("Who")
    reply["record"]["reading"]["capture"]["packet"] = "0" * 64
    with pytest.raises(cli.ReadingError):
        cli._checked(reply)


def test_glyph_layer_survives_without_the_underlying_text():
    class Change(Fixture):
        def open(self, source):
            super().open(source)
            self.field = _Fixed(glyphs("you"), glyphs("You"))
            return self

    seq = question_series.Native(Change(), language())
    desk = room.Workspace(SimpleNamespace(writer=None), study=seq)
    reply = desk.fresh("Who?", mode="study", page="you")
    got = cli._checked(reply)
    evidence = got.record["reading"]
    assert evidence["changed"] == [0] and evidence["view"]["text"] == "You"
    assert got.record["page"]["text"] == "you"
    assert app.value(got.files["view.eqg"], 4096)[1] == glyphs("You")
    assert app.value(got.files["page.eqg"], 4096)[1] == glyphs("you")
    reply["record"]["reading"]["view"]["marks"] = 2
    with pytest.raises(cli.ReadingError):
        cli._checked(reply)


def test_study_cameras_share_language_model_and_isolate_turns(monkeypatch):
    import sys
    import equisymbol as eq

    net = Fixture()
    camera = Fixture(word=True)
    builds = []

    def restore(pin, shared):
        assert pin == app.RELEASES["printed"] and shared is net
        builds.append(True)
        return camera

    module = SimpleNamespace(load=restore)
    monkeypatch.setitem(sys.modules, "equisymbol.desktop_capture", module)
    monkeypatch.setattr(eq, "desktop_capture", module, raising=False)
    native = question_series.Native(net, "cited")
    desk = room.Workspace(SimpleNamespace(writer=None), study=native)
    opts = dict(mode="study", page="XYZ")
    choice = dict(camera="lines")
    with pytest.raises(ValueError):
        desk.fresh("Why?", **opts, selection=choice)
    native.enable_lines()
    native.enable_lines()
    assert len(builds) == 1
    first = desk.fresh("Why?", **opts, selection=choice)
    reply = cli._checked(first)
    assert reply.text == "No" and reply.record["reading"]["network"] == "printed"
    assert cli._checked(desk.follow("What?", first["continuation"])).text == "No"
    reset = desk.fresh("Why?", **opts)
    assert cli._checked(reset).text == "YZ"
    assert reset["record"]["number"] == 1
    assert desk.follow("Why?", first["continuation"]) == {"error": "expired"}
    for wrong in [
        {"camera": True},
        {"camera": "lines", "extra": 0},
        {"camera": "other"},
    ]:
        with pytest.raises(ValueError):
            desk.fresh("Why?", **opts, selection=wrong)
    with pytest.raises(ValueError):
        native.ask("Why?", lines=True)
    with pytest.raises(ValueError):
        question_series.Native(net, "english").enable_lines()


def test_exclusive_reader_options_and_routes():
    for args in [[], ["--cpu"], ["--port", "8567"], ["--check"]]:
        setting = room.options(["--study-only", *args])
        assert setting.study_only and not setting.all
    for args in [["--library"], ["--all"], ["--workspace"], ["--study", "english"]]:
        with pytest.raises(SystemExit):
            room.options(["--study-only", *args])
    single = SimpleNamespace(capabilities={"about": {"only": "study"}})
    for body in (
        {},
        {"room": "receipt"},
        {"room": "new", "mode": "compose"},
        {"room": "papers"},
    ):
        with pytest.raises(ValueError):
            room.Application.respond(single, body)


def test_exclusive_live_release_binding():
    net = question_series.Native(Fixture(), "printed")
    net.release = "1" * 64
    desk = room.Workspace(SimpleNamespace(writer=None), study=net)
    resp = desk.fresh("Why?", mode="study", page="XYZ")
    assert cli._checked(resp).record["reading"]["reader"] == net.release


def test_single_model_conversation_options():
    for args in [[], ["--port", "8637"], ["--check"]]:
        parsed = room.options(["--study-only", "--motion", *args])
        assert parsed.study_only and parsed.motion
    for args in [[], ["--all"], ["--study-only", "--cpu"], ["--study-only", "--books"]]:
        with pytest.raises(SystemExit):
            room.options(["--motion", *args])
