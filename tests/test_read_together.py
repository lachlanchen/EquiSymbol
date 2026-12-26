"""Browser extension, physical reading and per-tab isolation. No model weights."""

import json
from base64 import b64decode
from types import SimpleNamespace
from pathlib import Path

import pytest
from equisymbol import read_together as room
from equisymbol.visual_dialogue import reading


def test_assets_present():
    merged = room.script(room.glyph_table.script(room.table.script(False))).decode()
    assert (
        merged.count("function asPassage(") == 1 and merged.count("submit(true)") == 1
    )
    assert "sheet.png" in merged and "function spanControls" in merged
    with pytest.raises(RuntimeError):
        room.script(b"let old = false;")
    names = Path("ilm-together-files.txt").read_text().splitlines()
    assert set(Path("ilm-passage-files.txt").read_text().splitlines()) <= set(names)
    assert all(Path(n[1:]).is_file() for n in names)


def test_span_invalid_or_crossed_session(monkeypatch):
    t = SimpleNamespace(token="private", epoch=4, slot={"page": None})
    msg = {"tab": "private", "version": 4, "op": "passage"}
    for edit in (
        {"tab": "other"},
        {"version": 5},
        {"input": {"kind": "path"}},
        {"follow": True},
        {"mode": "write"},
        {},
    ):
        with pytest.raises(ValueError):
            room.read_answer(None, t, msg | edit)


def test_only_new_reading_and_saved_reply(monkeypatch):
    first = Path("evidence/stream-v1/passage/first")
    reply = json.loads((first / "reply.json").read_text())
    files = {k: (first / k).read_bytes() for k in reply["files"]}
    restored = room.language.see(files["answer.eqg"])
    result = SimpleNamespace(
        eqg=files["answer.eqg"],
        png=files["answer.png"],
        report=reply,
        text=reply["text"],
        glyphs=restored.glyphs,
        stop=reply["stop"],
        files=files,
    )
    q = reading.take("Question?")

    class Tab:
        epoch = 7
        token = "private"
        slot = {"page": reading.take("Which page?"), "question": q}

        def reset(self):
            self.epoch += 1

        def state(self):
            return dict(version=self.epoch)

    tab = Tab()
    msg = dict(op="passage", tab=tab.token, version=tab.epoch)
    calls = []

    def issue(core, page, question):
        calls.append((core, page, question))
        if len(calls) == 1:
            raise ValueError("camera")
        return result

    monkeypatch.setattr(room.passage, "read", issue)
    with pytest.raises(ValueError, match="camera"):
        room.read_answer("model", tab, msg)
    assert tab.epoch == 7
    answer = room.read_answer("model", tab, msg)
    assert answer["version"] == 8 and calls == [("model", tab.slot["page"], q)] * 2
    out = answer["answer"]
    assert b64decode(out["stream"]) == files["answer.eqg"]
    assert b64decode(out["reading"]["decisions"]) == files["decisions.eqg"]
    assert b64decode(out["reading"]["page"]) == files["sheet.png"]
    with pytest.raises(ValueError):
        room.read_answer("model", tab, msg)
