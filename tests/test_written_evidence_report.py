from research.written_evidence import confirm, publish
import pytest


def test_outputs_are_distinct_from_bound_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(publish, "E", tmp_path)
    monkeypatch.setattr(publish.c, "cost", lambda t: {"wall_s": 1})
    key = tmp_path / "protocol.md"
    key.write_bytes(b"input")
    out = {"x": "output"}
    publish.seal("part", None, [key], files=out)
    book = publish.c.read(tmp_path / "part.json")
    assert book["files"] == out
    assert book["bindings"][str(key)] == publish.c.sha(key)


def test_replay_checks_all_updates():
    first = dict(step=1, lr=0.1, **{k: [1, 2, 3, 4] for k in confirm.ARMS})
    other = dict(first, across=[1, 3, 3, 4])
    assert confirm.compare([first], [other])["across"] == [0, 1, 0, 0]
    with pytest.raises(ValueError):
        confirm.compare([first], [dict(other, lr=1.0)])
