import json
from contextlib import contextmanager
from hashlib import sha256
import pytest
from equisymbol import character_history as api
from equisymbol.visual_dialogue import reading
from test_reading_intention_forms import example, resolver


def test_save_and_open(tmp_path):
    folder = tmp_path / "问"
    answer = resolver(example()).interpret("Please show Z")
    info = api.save(answer, folder)
    assert json.loads((folder / "record.json").read_bytes()) == json.loads(
        json.dumps(info)
    )
    assert reading.opaque((folder / "answer.eqg").read_bytes()) == answer.glyphs.ink
    for f, h in info["files"].items():
        assert sha256((folder / f).read_bytes()).hexdigest() == h
    with pytest.raises(FileExistsError):
        api.save(answer, folder)


def test_cli(monkeypatch, tmp_path):
    @contextmanager
    def fake(device):
        assert device == "cpu"
        yield resolver(example())

    monkeypatch.setattr(api, "open_history", fake)
    target = tmp_path / "answer"
    with pytest.raises(SystemExit):
        api.main(["--text", "Hi"])
    api.main(["--device", "cpu", "--text", "Please show Z", "--out", str(target)])
    assert (target / "answer.eqg").exists()
    with pytest.raises(SystemExit):
        api.main(["--device", "cpu", "--text", "Please show Z", "--out", str(target)])


def test_policy_rejects_automatic(monkeypatch):
    monkeypatch.setattr(
        api.form_answer, "document", lambda *args: dict(approved=True, chosen="auto")
    )
    with pytest.raises(ValueError, match="explicit"):
        api.release()
