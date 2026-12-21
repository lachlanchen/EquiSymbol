from contextlib import nullcontext
import json
from PIL import Image
import pytest
from equisymbol import quote_mark as app
from equisymbol.visual_dialogue import reading
from test_temporary_letters import fake

pytest_plugins = ["test_shared_reader"]


def test_local_process(tmp_path, loaded, monkeypatch, capsys):
    item = fake(0)
    monkeypatch.setattr(app.sightline, "opened", lambda *_: nullcontext(loaded))
    monkeypatch.setattr(
        app.temporary_letters.slots, "locate", lambda d, image: item.sites
    )
    p = tmp_path / "source.png"
    item.original.save(p)
    out = tmp_path / "act"
    args = ["--page", str(p), "--out", str(out), "--text", "What?", "--visual"]
    app.main(args)
    info = json.loads(capsys.readouterr().out)
    assert info["channel"] == "picture" and info["sites"] == 2
    glyph = reading.opaque((out / "answer.eqg").read_bytes()).cells[0]
    assert glyph in item.available.cells
    assert glyph.original().tobytes() == Image.open(out / "answer.png").tobytes()
    assert (
        Image.open(out / "page.png").convert("RGB").tobytes()
        == item.original.convert("RGB").tobytes()
    )
    assert (out / "reading-1.png").is_file()
    q = app.arguments(
        [
            "--page",
            str(p),
            "--out",
            str(tmp_path / "second"),
            "--glyphs",
            str(out / "answer.eqg"),
        ]
    )
    assert app.materials(q)[1].cells == (glyph,)
    with pytest.raises(SystemExit):
        app.arguments(args)


def test_no_ink(tmp_path, loaded):
    m = app.quote(
        app.letter_reader.Reader(loaded),
        "Which one?",
        Image.new("RGB", (277, 154), "white"),
        tmp_path / "empty",
    )
    assert m["output"]["stop"] == "abstain"
    assert not (tmp_path / "empty" / "answer.png").exists()
