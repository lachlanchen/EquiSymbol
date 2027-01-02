from pathlib import Path
from types import SimpleNamespace

import pytest
from equisymbol.single_writer import desk
from equisymbol.single_writer.__main__ import parse


def test_fixed_has_no_second_state():
    state = desk.Fixed("a" * 64)
    for n in desk.MODES:
        state.select(n)
        assert state.deltas[n] == "a" * 64
    with pytest.raises(ValueError):
        state.select("fallback")
    with pytest.raises(TypeError):
        state.deltas["number"] = "b" * 64
    assert not hasattr(state, "net")


def test_fields():
    src, q, config = parse(["--text", "A", "--question-file", "where.eqr"])
    assert src == "A" and q == Path("where.eqr") and config.mode == "answer"
    assert parse(["--file", "one.png", "--mode", "number"])[2].mode == "number"
    assert parse(["--text", "一"])[2].mode == "read"
    assert parse([])[:2] == (None, None)
    with pytest.raises(SystemExit):
        parse(["--mode", "work", "--question", "X", "--text", "Z"])


def test_corrupt_update(tmp_path):
    path = tmp_path / "x"
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match="Incorrect common"):
        desk.weights(path, "0" * 64)


def test_identity_must_survive_submit():
    old = SimpleNamespace(net=None)

    def other(*args, **kwargs):
        return SimpleNamespace(report={"parameters": "other"})

    engine = desk.Application(SimpleNamespace(writer=old, submit=other), "expected")
    with pytest.raises(RuntimeError, match="Unrecognized"):
        engine.submit("A", "work")
    with pytest.raises(ValueError):
        engine.submit("A", "answer", "q", temporary=True)
