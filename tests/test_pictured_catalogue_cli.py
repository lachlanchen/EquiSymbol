"""A request contains only the photographed or written question. No answer cues."""

import json
from contextlib import contextmanager
from types import SimpleNamespace
import pytest
from equisymbol import sightline_model as app
from equisymbol.visual_dialogue import shared_reader, volume


def test_entry_point(tmp_path, monkeypatch, capsys):
    seen = []

    def ask(*parts):
        seen.append(parts)
        return SimpleNamespace(
            glyphs=None,
            save=lambda out: dict(
                title=dict(name=None),
                stop=None,
                status="no_title",
                direction={},
                source="book",
            ),
        )

    @contextmanager
    def shelf():
        yield SimpleNamespace(ask=ask)

    @contextmanager
    def opened(*args, **kwargs):
        yield SimpleNamespace(about={"arm": "original"}, books=shelf)

    monkeypatch.setattr(app, "opened", opened)
    flags = [
        "--text",
        "从古到今，水怎么写？",
        "--drawings",
        "--out",
        str(tmp_path / "reply"),
    ]
    app.main(flags)
    assert seen == [(flags[1],)]
    row = json.loads(capsys.readouterr().out)
    assert row["glyphs"] is None and row["status"] == "no_title"
    for rest in (
        ["--page-text", "木"],
        ["--serve"],
        ["--sight"],
        ["--limit", "9"],
        ["--document"],
        ["--photo"],
        ["--option", "林"],
    ):
        with pytest.raises(SystemExit):
            app.arguments(flags + rest)


def test_library_is_explicit(tmp_path, monkeypatch):
    monkeypatch.setattr(volume, "CATALOGUE", tmp_path / "missing")
    for trial, error in (("original", FileNotFoundError), ("adapted", ValueError)):
        with pytest.raises(error):
            with shared_reader.Reader.books(SimpleNamespace(about={"arm": trial})):
                raise AssertionError
