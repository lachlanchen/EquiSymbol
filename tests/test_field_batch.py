"""The batch interface is an ordered series of the same local requests."""

import json
import io
from contextlib import contextmanager

import pytest

from equisymbol.field_studio import batch, release
from equisymbol.ink_translation.desk import Answer


class Strip:
    def __init__(self, value):
        self.eqr = value
        self.text = "图"

    def save(self, path):
        path.mkdir()
        (path / "reading.eqr").write_bytes(self.eqr)


class Engine:
    def __init__(self):
        self.received = []

    def submit(self, page, mode, question=None, **options):
        self.received.append((page, mode, question, options))
        source = Strip(page if isinstance(page, bytes) else b"photo")
        if mode == "read":
            return Answer(source, None, source, dict(status="shown"))
        return Answer(
            source,
            None,
            Strip(b"only visible in the stream"),
            dict(
                status="limit" if mode == "work" else "answer",
                accepted=False,
                writing=dict(stop="limit" if mode == "work" else "eos"),
            ),
        )


def test_sequence(tmp_path):
    base = tmp_path / "list"
    base.mkdir()
    (base / "photo.png").write_bytes(b"example")
    (base / "steps.jsonl").write_text(
        "\n".join(
            [
                '{"mode":"quick","page":{"file":"photo.png"},"question":"When?"}',
                '{"mode":"read","page":{"reply":1}}',
                '{"mode":"work","page":{"tokens":[4,7,9]}}',
                '{"mode":"read","page":{"reply":3}}',
                '{"mode":"answer","page":{"reply":2},"question":{"reply":1}}',
            ]
        )
    )
    rows = []
    engine = Engine()
    dest = tmp_path / "written"
    with (base / "steps.jsonl").open("rb") as f:
        assert batch.run(f, base, dest, engine, release.Modes(), rows.append) == 2
    assert [r["line"] for r in rows] == [1, 2, 3, 4, 5]
    assert rows[0]["accepted"] is False
    assert rows[0]["stream"] == "0001/answer/reading.eqr"
    assert rows[1]["stream"] == "0002/input/reading.eqr"
    assert rows[1]["sha256"] == rows[0]["sha256"]
    assert rows[2]["stop"] == "limit" and not rows[2]["complete"]
    assert (dest / rows[2]["stream"]).exists() and "error" in rows[3]
    assert engine.received[0][:3] == (base / "photo.png", "answer", "When?")
    assert engine.received[0][3]["layout"] == "quick-rows"
    assert engine.received[1][0] == b"only visible in the stream"
    assert engine.received[2][0] == [4, 7, 9]
    assert engine.received[3][2] == engine.received[1][0] == engine.received[3][0]
    with pytest.raises(FileExistsError):
        batch.run(io.BytesIO(b""), base, dest, engine, release.Modes(), rows.append)


@pytest.mark.parametrize(
    "bad",
    [
        {"mode": "recall"},
        {"mode": "paths"},
        {"mode": "paragraph"},
        {"layout": "paragraph"},
        {"layout": "quick-rows"},
        {"mode": "quick"},
        {"mode": "answer"},
        {"mode": "read", "question": None},
        {"page": {"tokens": [True]}},
        {"page": {"tokens": [-1]}},
        {"page": {"reply": False}},
        {"page": {"file": "../elsewhere"}},
        {"mode": "read", "temporary": 1},
        {"mode": "read", "ordinal": 0},
        {"extra": 1},
    ],
)
def test_rejected(tmp_path, bad):
    with pytest.raises(batch.Invalid):
        batch.request(
            json.dumps({"mode": "read", "page": "hi", **bad}).encode(),
            tmp_path,
            {},
            release.Modes(),
        )


def test_bad_ink(tmp_path):
    p = tmp_path / "r"
    p.write_bytes(b"bad")
    with pytest.raises(batch.Invalid, match="changed"):
        batch.field(dict(reply=1), tmp_path, {1: (p, "abc")})
    folder = tmp_path / "sources"
    folder.mkdir()
    (folder / "r").symlink_to(p)
    with pytest.raises(batch.Invalid):
        batch.field(dict(file="r"), folder, {})


def test_large_lines(monkeypatch, tmp_path):
    monkeypatch.setattr(batch, "MAX_LINE", 128)
    monkeypatch.setattr(batch, "MAX_ROWS", 4)
    rows = []
    engine = Engine()
    stream = io.BytesIO(
        b"*" * 500
        + b'\n{"mode":"read","mode":"other","page":"secret"}\n\n{"page":"a","mode":"read"}\n'
    )
    assert (
        batch.run(
            stream, tmp_path, tmp_path / "output", engine, release.Modes(), rows.append
        )
        == 2
    )
    assert len(rows) == 4 and len(engine.received) == 1 and rows[-1]["line"] == 4
    assert "secret" not in json.dumps(rows)
    with pytest.raises(batch.Invalid):
        list(batch.lines(io.BytesIO(b"\n" * 5)))


def test_one_lease(tmp_path, monkeypatch, capsys):
    from equisymbol.field_studio import __main__ as cli

    rows = tmp_path / "list.jsonl"
    rows.write_text(
        '{"mode":"read","page":"here"}\n{"mode":"read","page":{"reply":1}}\n'
    )
    engine = Engine()
    opened = []

    @contextmanager
    def owner(profile, factory):
        opened.append("open")
        try:
            yield engine
        finally:
            opened.append("closed")

    monkeypatch.setattr(cli, "opened", owner)
    monkeypatch.chdir(tmp_path)
    assert cli.main(["--out", "saved", "--batch", "list.jsonl"]) == 0
    result = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert opened == ["open", "closed"]
    assert len(result) == 2 and engine.received[1][0] == b"photo"
    assert (tmp_path / "saved" / result[-1]["stream"]).read_bytes() == b"photo"
    assert tmp_path == tmp_path.cwd()


def test_sampled():
    key = "a" * 64
    enabled = release.Modes(key, key, True, False)
    _, args, options = batch.request(
        b'{"mode":"paths","page":"a","ordinal":42}', None, {}, enabled
    )
    assert args == ("a", "paths", None) and options["ordinal"] == 42
    with pytest.raises(batch.Invalid):
        batch.request(b'{"mode":"paths","page":"a","ordinal":true}', None, {}, enabled)
