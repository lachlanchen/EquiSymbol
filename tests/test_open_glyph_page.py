from base64 import b64decode
import json
from runpy import run_path

import pytest
from equisymbol import glyphs as api
from equisymbol.day import workbook as w
from equisymbol.day.read import run


@pytest.fixture
def camera(monkeypatch):
    fx = run_path("tests/test_visual_memory.py")
    strip = fx["strip"]

    class Eye(fx["TestReader"]):
        opens = 0

        def open(self, src):
            self.opens += 1
            return super().open(src)

    network = Eye()
    monkeypatch.setitem(
        w.READERS,
        "english",
        dict(pin=w.RELEASES["english"], previous=True, compact=True, bookmark=True),
    )
    monkeypatch.setattr(w, "restore", lambda _: network)
    return api.Reader("english"), network, strip


def test_page_survives_question_swap(camera):
    reader, network, strip = camera
    with reader.open(strip(181)) as one, reader.open(strip(179)) as two:
        assert network.opens == 2
        q = strip(1)
        first = one.ask(q)
        second = one.ask(q)
        other = two.ask(q)
        assert first.answer.eqg == second.answer.eqg == other.answer.eqg
        assert not other.record["offered_previous"]
        assert second.record["used_previous"]
        assert one.ask(q).record["locations"][0]["start"] == 125
        one.reset()
        assert first.answer.eqg == one.ask(q).answer.eqg
        assert network.opens == 2
    one.close()
    for f in [lambda: one.ask(q), one.reset, one.__enter__]:
        with pytest.raises(ValueError, match="closed"):
            f()


def test_bad_reply_does_not_advance(camera, monkeypatch):
    reader, _, strip = camera
    with reader.open(strip(181)) as book:
        first = book.ask(strip(1))
        with monkeypatch.context() as s:

            def broken(*a, **kw):
                raise ArithmeticError("invalid packet")

            s.setattr(w, "strip_result", broken)
            with pytest.raises(ArithmeticError):
                book.ask(strip(4))
        next_answer = book.ask(strip(1))
        assert next_answer.answer.eqg == first.answer.eqg
        assert next_answer.record["memory"]["route"] == "live"
        assert next_answer.record["bookmark"]["last"] == 1
        assert book.ask(strip(1)).record["locations"][0]["start"] == 125


@pytest.mark.parametrize("separate", [True, False])
def test_multiple_files_command(camera, tmp_path, separate):
    _, network, strip = camera
    path = tmp_path / "a.eqg"
    q = tmp_path / "b.eqg"
    for src, n in ((path, 181), (q, 1)):
        src.write_bytes(b64decode(api._input(strip(n))["data"]))
    out = tmp_path / "dest"
    args = ["--reader", "english", "--page-file", str(path), "--out", str(out)] + [
        "--question-file",
        str(q),
    ] * 3
    if separate:
        args.append("--independent")
    assert run(args) == 0 and network.opens == 1
    index = json.loads((out / "index.json").read_bytes())
    assert [r["history"] for r in index["rows"]] == [False, not separate, not separate]
    assert json.loads((out / "003" / "record.json").read_bytes())["locations"][0][
        "start"
    ] == (23 if separate else 125)
    with pytest.raises(SystemExit):
        run(args)
    assert network.opens == 1


def test_missing_input(camera, tmp_path):
    _, network, _ = camera
    with pytest.raises(SystemExit):
        run(["--out", str(tmp_path / "x"), "--page", "text"])
    with pytest.raises(SystemExit):
        run(
            ["--out", str(tmp_path / "y"), "--question", "How?", "--page-file", "x.pdf"]
        )
    assert network.opens == 0
    with pytest.raises(ValueError):
        api.Reader("printed").open("irrelevant")


def test_files_from_elsewhere(camera, tmp_path, monkeypatch):
    _, network, strip = camera
    monkeypatch.setenv("ILM_CALLER_DIRECTORY", str(tmp_path))
    for src, n in (("p.eqg", 182), ("q.eqg", 1)):
        (tmp_path / src).write_bytes(b64decode(api._input(strip(n))["data"]))
    assert (
        run(
            [
                "--reader",
                "english",
                "--page-file",
                "p.eqg",
                "--question-file",
                "q.eqg",
                "--out",
                "here",
            ]
        )
        == 0
    )
    assert network.opens == 1 and (tmp_path / "here/001/answer.eqg").is_file()
