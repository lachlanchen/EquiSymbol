"""Exercise the installed application protocol on a loopback ephemeral port."""

from base64 import b64encode
from hashlib import sha256
import json
import os
import subprocess
from threading import Thread
from types import SimpleNamespace as NS

import pytest

import ilm_client as cli
from equisymbol.document_eye import room


def reply(ticket=None):
    payload = {
        "written.eqg": b"eqglyph\x01example",
        "written.png": b"png",
        "question.png": b"in",
    }
    return dict(
        files={k: b64encode(v).decode() for k, v in payload.items()},
        record=dict(
            mode="discuss",
            sha256={k: sha256(v).hexdigest() for k, v in payload.items()},
            answer=dict(text="书", stop="eos", valid=True),
        ),
        continuation=ticket,
        seconds=0.1,
    )


class Fixture:
    library = uploaded = None
    until = 0

    def __init__(self):
        self.net = NS(about={"modes": ["discuss"], "writer": True})
        self.clear()
        self.seen = []

    def features(self):
        return dict(books=[], about=self.net.about)

    def clear(self):
        self.ticket = None

    def fresh(self, q, *, page=None, selection=None, mode=None):
        self.seen.append((q, page, selection, mode))
        if q == "expired":
            return dict(error="expired")
        self.ticket = "a" * 64
        return reply(self.ticket)

    def follow(self, q, key):
        if key != self.ticket:
            return dict(error="expired")
        self.ticket = "b" * 64
        return reply(self.ticket)


@pytest.fixture()
def server():
    workspace = Fixture()
    with room.Application(workspace, port=0) as net:
        t = Thread(target=net.serve_forever, kwargs=dict(poll_interval=0.015))
        t.start()
        try:
            yield net.server_port, workspace
        finally:
            net.shutdown()
            t.join(3)
            assert not t.is_alive()


def test_reader(server, tmp_path):
    port, w = server
    r = cli.Reader(port)
    assert r.capabilities()["about"]["writer"]
    doc = tmp_path / "no extension"
    doc.write_bytes(b"%PDF-original")
    a = r.ask("last 学?", doc, page=3)
    assert a.text == "书" and a.complete and r.can_follow
    assert w.seen[-1] == ("last 学?", doc.read_bytes(), {"page": 3}, "auto")
    with pytest.raises(TypeError):
        a.files["bad"] = b""
    target = a.save(tmp_path / "output")
    assert a.glyphs == (target / "written.eqg").read_bytes() and a.picture == b"png"
    assert not (target.stat().st_mode & 0o077)
    assert w.ticket not in (target / "record.json").read_text("utf8")
    with pytest.raises(FileExistsError):
        a.save(target)
    r.follow([1, 2])
    assert r.can_follow
    r.ask(a.glyphs, [11], mode="wide")
    assert w.seen[-1] == (a.glyphs, [11], None, "wide")
    r.ask([2, 7], book="*")
    assert w.seen[-1] == ([2, 7], None, {"book": None}, "auto")
    r.ask(b"img", edition="one", mode="entry")
    assert w.seen[-1] == (b"img", None, {"edition": "one"}, "entry")
    w.clear()
    with pytest.raises(cli.ReadingError, match="expired"):
        r.follow("again")
    assert not r.can_follow
    with pytest.raises(cli.ReadingError, match="No active"):
        r.follow("lost")


def test_standalone(server, tmp_path):
    port, w = server
    binary = os.path.abspath("tools/ilm-read")

    def call(*args):
        return subprocess.run(
            [binary, "--port", str(port), *args],
            text=True,
            input="字",
            capture_output=True,
            timeout=10,
            cwd=tmp_path,
        )

    assert json.loads(call("--list").stdout)["modes"] == ["discuss"]
    result = call("-", "--follow", "which?", "--out", "data")
    assert result.returncode == 0, result.stderr
    assert w.seen[-1][0] == "字"
    a, b = map(json.loads, result.stdout.splitlines())
    assert [a["text"], b["turn"]] == ["书", 2]
    for row in [a, b]:
        assert (tmp_path / row["path"] / row["picture"]).read_bytes() == b"png"
    assert call("--ids", "1", "3", "--out", "data").returncode == 2
    assert len(w.seen) == 1


@pytest.mark.parametrize(
    "case", ["rogue", "path", "payload", "missing", "digest", "stop", "nan", "reuse"]
)
def test_fail_closed(case):
    a = reply("a" * 64)
    rec, files = a["record"], a["files"]
    if case == "rogue":
        files["doc"] = "xx"
    if case == "payload":
        files["written.png"] = "ABCD"
    if case == "digest":
        rec["sha256"]["written.eqg"] = "0" * 64
    if case == "missing":
        del files["written.eqg"], rec["sha256"]["written.eqg"]
    if case in ("path", "reuse"):
        key = "../else" if case == "path" else "record.json"
        files[key] = ""
        rec["sha256"][key] = sha256(b"").hexdigest()
    if case == "stop":
        rec["answer"]["valid"] = 1
    if case == "nan":
        a["seconds"] = float("nan")
    with pytest.raises(cli.ReadingError):
        cli._checked(a)


def test_ambiguity():
    with pytest.raises(cli.ReadingError):
        cli._unique([("a", False), ("a", True)])
    a = reply()
    a["record"].update(mode="plates", selection={"status": "ambiguous"})
    b = cli._checked(a)
    assert b.text is None and b.stop == "ambiguous" and not b.complete
    assert cli._item(b"EQPpos01abc")["kind"] == "eqp"


@pytest.mark.parametrize(
    "x", [[True], [-1], [], [2**31], b"", b"%PDF-", " ", "a" * 8193]
)
def test_invalid_input(x):
    with pytest.raises(ValueError):
        cli._item(x)


def test_passage_and_text_file(server, tmp_path):
    port, w = server
    r = cli.Reader(port)
    text = "第一行𠮷\nThe second line.\r\n"
    for name in ("note.txt", "READ.TXT"):
        path = tmp_path / name
        path.write_bytes(text.encode("utf-8-sig"))
        r.ask("a", path)
        assert w.seen[-1][:2] == ("a", text)
        r.ask(path)
        assert w.seen[-1][:2] == (text, None)
        for invalid in (b"\0rest", b"\xff", b" ", b"Z" * 8193):
            path.write_bytes(invalid)
            with pytest.raises(ValueError):
                r.ask("a", path)
    assert cli.main(["source?", "--passage", text, "--port", str(port)]) == 0
    assert w.seen[-1][:2] == ("source?", text)
    with pytest.raises(SystemExit):
        cli.main(["x", "--document", str(path), "--passage", text, "--port", str(port)])


def test_approximate_requires_address(server):
    port, w = server
    reader = cli.Reader(port)
    reader.ask("word", mode="entry", edition="dictionary", suggest=True)
    assert w.seen[-1][2] == dict(edition="dictionary", suggest=True)
    for kw in (dict(mode="date"), dict(mode="plates", edition="a"), dict()):
        with pytest.raises(ValueError):
            reader.ask("?", suggest=True, **kw)
    result = reply()
    result["record"].update(
        mode="date",
        reading="winner",
        search="agreement",
        suggestion=True,
        output=dict(tag=dict(text="XIII")),
        status="ready",
        stop="complete",
    )
    for suffix in ("png", "eqg"):
        new = "answer." + suffix
        old = "written." + suffix
        result["files"][new] = result["files"].pop(old)
        hashes = result["record"]["sha256"]
        hashes[new] = hashes.pop(old)
    report = cli._checked(result).summary()
    assert (
        report["suggestion"]
        and report["match"] == "winner"
        and report["code"] == "XIII"
    )
