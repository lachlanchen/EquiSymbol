from pathlib import Path
from types import SimpleNamespace

import pytest

from equisymbol.ink_translation import (
    addresses as a,
    cli,
    runtime as rt,
    service as srv,
)


def table():
    return a.Runs([[[k], -1.0, 1] for k in range(32, 127)])


def test_inputs():
    assert srv.field(dict(value="  A  ", kind="text")) == "  A  "
    assert srv.field(dict(value="[1,3,5,7]", kind="tokens")) == [1, 3, 5, 7]
    for kind, value in [
        ("text", "  "),
        ("tokens", "[true]"),
        ("tokens", "[4.5]"),
        ("tokens", "[]"),
        ("tokens", "{}"),
        ("tokens", "[-1]"),
        ("file", "eA=="),
        ("file", "?"),
        ("unknown", "abc"),
    ]:
        with pytest.raises(ValueError):
            srv.field(dict(kind=kind, value=value))
    for name in ("group.png", "visit.png"):
        image = srv.field(
            dict(kind="file", value=srv.encode((srv.WEB / name).read_bytes()))
        )
        assert image.width > 250 and image.height > 50


def test_long_lines():
    reader = table()
    for length in [1, 2, 4, 90, 93, 94, 95, 96, 160, 200, 240, 241, 543, 999]:
        for z in [
            b"A",
            b"NO  WORD ",
            b"x \x7f A. B ",
            b"abcd efgh. ijkl mnop? q rst. ",
        ]:
            text = (z * length)[:length].strip()
            parts = rt.sections(text, reader)
            out = bytearray(b" " * len(text))
            for q in parts:
                assert len(q.tokens) <= a.MAX_RUN and q.end - q.first <= a.MAX_SOURCE
                original = text[q.first : q.end]
                assert reader.unpack(list(q.tokens)) == b" ".join(original.split())
                out[q.first : q.end] = original
            assert bytes(out) == text
            if len(parts) > 1:
                with pytest.raises(ValueError):
                    rt.sections(text, reader, multiple=False)
    x = b"A" * 60 + b". " + b"very long " * 20
    assert rt.sections(x, reader)[0].end == 61
    with pytest.raises(ValueError):
        rt.sections(b" " * 150, reader)
    with pytest.raises(ValueError):
        rt.sections(b"A" * 3000, reader)


def test_even_spaces_are_verified():
    reader = table()

    def damaged(ids):
        return table().unpack(ids).replace(b" ", b"")

    reader.unpack = damaged
    with pytest.raises(ValueError, match="coverage"):
        rt.sections(b"A B", reader)


def test_one_shot(tmp_path):
    path = tmp_path / "input.png"
    p, q, args = cli.parse(["--file", str(path), "--question", "Who?"])
    assert args.mode == "answer" and p == path and q == "Who?"
    assert cli.parse(["--text", "What?"])[2].mode == "translate"
    for args in (
        ["--question", "Who?"],
        ["--mode", "answer", "--file", str(path)],
        ["--text", "D", "--out", str(tmp_path)],
        ["--no-open", "--text", "a"],
    ):
        with pytest.raises(SystemExit):
            cli.parse(args)


def test_checkpoints_are_authenticated(tmp_path):
    with pytest.raises(ValueError, match="Incorrect model"):
        rt.require(Path(srv.WEB / "group.png"), "0" * 64)
    with pytest.raises(ValueError):
        srv.field(SimpleNamespace(kind="text", value="A"))
    with pytest.raises(ValueError, match="single-cell"):
        cli.intervention("one")
