"""The application contract compares the answer and the place it came from."""

from hashlib import sha256
from types import SimpleNamespace
import json

import pytest

from research.paired_type.delivery import compare
from equisymbol import paired_page as app


def test_application_release(tmp_path, monkeypatch):
    f = tmp_path / "index"
    monkeypatch.setattr(app, "CARD", f)
    data = dict(
        stage="delivery",
        interchangeable=True,
        sessions=512,
        same=1024,
        base=app.paper_reader.ROOT,
        optics={"arm": "pair"},
    )

    def sign(**extra):
        raw = json.dumps(data | extra).encode()
        f.write_bytes(raw)
        return sha256(raw).hexdigest()

    key = sign()
    assert app.read(key) == data["optics"]
    with pytest.raises(ValueError):
        app.read(sign(same=1023))
    with pytest.raises(ValueError):
        app.read(key)


def test_replay():
    fail = {"stop": "unavailable", "message": "short"}
    assert compare(fail, fail, {}, None) == ([], [], None)
    assert compare(fail, fail | {"message": "long"}, {}, None)[0] == ["reason"]
    assert compare(fail, {"stop": "complete"}, {}, None)[0] == ["stop"]
    word = dict(sha="sample", image="p", boxes=[(3, 1, 6, 5)])
    local = {"sample": b"a", "p": b"b"}
    saved = SimpleNamespace(read=local.__getitem__)
    row = dict(
        stop="complete",
        cuts=None,
        boxes=((2, 5, 8, 9),),
        probability=0.5,
        answer=word,
        original=word,
        page=word,
        question=word,
    )
    other = json.loads(json.dumps(row))
    assert compare(row, other, local, saved) == ([], [], 0.0)
    assert compare(row | dict(start=4), other, local, saved)[0] == ["start"]
    assert compare(row | dict(probability=0.25), other, local, saved) == ([], [], 0.25)
    with pytest.raises(AssertionError):
        compare(row, other, local | {"p": b"x"}, saved)
