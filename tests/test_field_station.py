"""Foreground field lookups never use the historical case table or a language writer."""

from types import SimpleNamespace as Stub
from pathlib import Path
import pytest

from equisymbol.document_eye import field_station as s
from research.printed_fields import serve

CHOICE = {"entry": {"jin-root": True, "jin-affix": False, "ayto": False}, "date": True}


def test_restrict_edition_and_no_writer(monkeypatch):
    calls = []

    def ask(net, volume, q, edition, task, pin):
        calls.append([edition, task, q])
        return Stub(record=dict(status="ready"), files={})

    monkeypatch.setattr(s, "issue", ask)
    item = Stub(title="text", index=Stub(details=[{}]))
    desk = s.Desk(None, dict.fromkeys(s.BOOKS, item), CHOICE, "release")
    assert [(i["id"], i["tasks"]) for i in desk.details()] == [
        ("ayto", ["date"]),
        ("jin-root", ["entry"]),
    ]
    app = serve.room.Workspace(Stub(writer=None, about={}), fields=desk)
    assert app.features()["fields"]
    for test in ("jin-affix", "xx", "ayto", None, 1, [], {}):
        with pytest.raises(ValueError):
            app.fresh("foo", mode="entry", selection=dict(edition=test))
    for bad in (None, {"page": 22, "edition": "ayto"}, [], {"book": "ayto"}):
        with pytest.raises(ValueError):
            app.fresh("a", mode="date", selection=bad)
    with pytest.raises(ValueError):
        app.fresh("a", mode="date", page=b"mine", selection=dict(edition="ayto"))
    assert calls == []
    assert (
        app.fresh("original", mode="date", selection=dict(edition="ayto"))[
            "continuation"
        ]
        is None
    )
    assert (
        app.fresh([5], mode="entry", selection=dict(edition="jin-root"))["record"][
            "status"
        ]
        == "ready"
    )
    assert calls == [["ayto", "date", "original"], ["jin-root", "entry", [5]]]


def test_refuse_bad_public_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "RELEASE", tmp_path)
    with pytest.raises(ValueError, match="Missing"):
        s.records("f" * 64)
    (tmp_path / "check.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="Changed"):
        s.records("f" * 64)
    with pytest.raises(ValueError):
        s.Volume.restore(
            Stub(pdf=Path("file"), original="test"), Stub(pdf="test"), b"wrong"
        )


def test_physical_inputs_are_all_first_class():
    for word in ("language", "When was the word language first used?"):
        expected = s.d.eye.question(word)
        for kind, item in serve.versions(word):
            im = s.d.eye.question(item)
            assert s.pages.identity(im) == s.pages.identity(expected), kind
