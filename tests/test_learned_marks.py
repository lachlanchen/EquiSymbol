"""Exercise the original stroke, typed byte and picture-address interfaces."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace as NS
import json

import pytest
from PIL import Image

from test_visual_library import sign
from test_inline_glyphs import drive
from equisymbol import learned_marks as m
from equisymbol.visual_dialogue import inline, volume, reading, print_run, surface


requires_vocab = pytest.mark.skipif(
    not Path(".local/multimodal/base/tokenizer.json").is_file(),
    reason="uses local release vocabulary",
)


def sheet():
    table = volume.Table("Word", tuple(sign(i, str(i)) for i in range(3)))
    return m.edition.Sheet(table, table, dict(kind="book"))


def emit(s):
    pen = inline.Pen(s)
    digits = pen.ids.digits
    pictures = pen.ids.pictures
    for code in (
        digits[0],
        pictures[1],
        digits[1],
        pictures[0],
        pictures[1],
        surface.STOPS[0],
    ):
        assert pen.step(drive(code)) == code
    return pen.finish()


@requires_vocab
def test_picture_and_digit_address(tmp_path):
    s = sheet()
    out = emit(s)
    reply = m.to_reply(s, out, "page", inline.ports())
    question = reading.take("Show the first two in reverse.")
    result = m.edition.Answer("opened", question, None, s, None, reply, "page", {})
    meta, files = m.archive(result)
    assert meta["answer"]["text"] == "1\ufffc2\ufffc\ufffc"
    assert meta["answer"]["complete"] is True
    addresses = [s.rows[i].ink for i in (1, 0, 1)]
    assert list(reading.opaque(files["drawings.eqg"]).cells) == addresses
    assert print_run.recover(
        Image.open(BytesIO(files["answer.png"])), meta["answer"]["boxes"]
    ) == reading.opaque(files["answer.eqg"])
    m.exchange.save(tmp_path / "turn", meta, files)
    again = m.exchange.read("glyphs", tmp_path / "turn/drawings.eqg")
    assert list(reading.take(again).glyphs.cells) == addresses
    for bad in (inline.ports().digits[1], inline.ports().pictures[0]):
        with pytest.raises(ArithmeticError):
            m.to_reply(
                s,
                replace(out, feedback=(out.feedback[0], bad, *out.feedback[2:])),
                "page",
                inline.ports(),
            )
    with pytest.raises(ArithmeticError):
        m.to_reply(s, replace(out, feedback=out.feedback[:-1]), "page", inline.ports())


@requires_vocab
def test_follow_lacks_title_or_request(monkeypatch):
    s = sheet()
    reply = m.to_reply(s, emit(s), "index", inline.ports())
    question = reading.take("Original question")
    result = m.edition.Answer("opened", question, None, s, None, reply, "index", {})
    reader = object.__new__(m.Reader)
    reader.spec = dict(weights="fixture", trainable=30)
    reader.app = NS(about=dict(components=dict(body=500)))
    reader.respond = lambda *a, **kw: (result, False)
    calls = []

    def follow(app, payload, follow):
        calls.append((app, payload, follow))
        return NS(export=lambda: (dict(test=True), {"prefix.eqg": payload}))

    monkeypatch.setattr(m.visible_prefix, "follow", follow)
    info, files = reader.issue("Original question", follow="Which marks repeat?")
    assert calls == [(reader.app, files["drawings.eqg"], "Which marks repeat?")]
    assert info["system"]["parameters"] == 530
    assert files["followup/prefix.eqg"] == files["drawings.eqg"]
    assert info["followup"]["status"] == "written"
    reader.respond = lambda *a, **kw: (
        replace(result, status="title_absent", reply=None, sheet=None),
        None,
    )
    info, files = reader.issue("Absent", follow="Which marks repeat?")
    assert len(calls) == 1 and "answer.eqg" not in files
    assert info["followup"] == dict(status="no_drawings")


def test_terminal_dependency(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "ROOT", tmp_path)
    with pytest.raises(ValueError):
        m.accepted("page", None, tmp_path)
    path = tmp_path / "fit-page.json"
    path.write_text(json.dumps(dict(stage="fit-page", mode="page")))
    rc = dict(
        stage="recount",
        passed=True,
        logical=3840,
        cases=128,
        bindings={"fit-page.json": sha256(path.read_bytes()).hexdigest()},
    )
    recap = tmp_path / "recount.json"
    recap.write_text(json.dumps(rc))
    pin = sha256(recap.read_bytes()).hexdigest()
    assert m.accepted("page", pin, tmp_path)["mode"] == "page"
    path.write_text("{}")
    with pytest.raises(ValueError):
        m.accepted("page", pin, tmp_path)
    with pytest.raises(ValueError):
        m.accepted("shift", pin, tmp_path)
    with pytest.raises(ValueError):
        m.accepted("page", "0" * 64, tmp_path)


def test_cli(tmp_path):
    fields = [
        "--arm",
        "page",
        "--ask",
        "Give me the bronze inscription.",
        "--out",
        str(tmp_path / "out"),
    ]
    assert m.parse(fields).page is None
    for extra in (["--shelf", "--page", "A"], ["--limit", "97"], ["--follow", ""]):
        with pytest.raises(SystemExit):
            m.parse(fields + extra)
