"""Reader routing must expose the correct identity and keep the earlier option."""

from base64 import b64encode

import pytest

from equisymbol import linked_question as link
from equisymbol.day import follow as f
from equisymbol.day import questions, reader


def test_config():
    desk = f.Desk()
    lens = desk.about()["lens"]
    assert lens["default"] == f.KEY
    assert lens["readers"][reader.KEY]["pin"] == reader.PIN
    assert lens["readers"][f.KEY]["pin"] == f.PIN != reader.PIN
    assert not lens["readers"][f.KEY]["previous"]
    assert desk.key is None
    assert questions.Desk().about()["lens"]["default"] == "cited"


def test_loader(monkeypatch):
    seen = []
    monkeypatch.setattr(f, "Unified", lambda *args: seen.append(args) or object())
    desk = f.Desk()
    assert desk.load(f.KEY)
    assert not desk.load(f.KEY)
    assert seen == [(f.INDEX, f.PIN)]
    assert desk.key == f.KEY
    with pytest.raises(questions.BadInput):
        desk.answer(
            dict(
                mode="lens", reader=f.KEY, question={}, page={}, previous={"data": "a"}
            )
        )


def test_editor_no_restore():
    desk = f.Desk()
    raw = link.packet(link.marks("a"))
    message = desk.answer(
        dict(
            mode="insert",
            before="b",
            after="c",
            strip=dict(kind="pixels", data=b64encode(raw).decode()),
        )
    )
    assert message["stop"] - message["start"] == 1
    assert desk.key is None
