"""The same session handles files, visual questions, missing ink and open replies."""

from base64 import b64encode
from http.client import HTTPConnection
import json
from threading import Thread
from types import SimpleNamespace

import pytest
from equisymbol.document_eye import desk, session, __main__
from equisymbol.document_eye.runtime import Envelope


class Eye:
    about = {"release": "stub"}

    def __init__(self):
        self.calls = 0

    def page(self, page):
        self.calls += 1
        return ("visible", page)

    def ask(self, q, *, page):
        assert q and page

        def export(full):
            assert full
            return Envelope(dict(stop="complete"), {"selection.png": b"region"})

        return SimpleNamespace(export=export)


class Writer:
    about = dict(backbone="fixture", revision="v0", parameters=7)

    def ask(self, question, reference, arm, limit):
        assert arm == "original" and limit == 192
        return SimpleNamespace(
            text=question,
            eqg=None if reference else b"mark",
            stop="stop",
            files={"source/tape.eqg": b"question"},
            report={},
        )


def make():
    return session.Session(Eye(), Writer())


def test_single_contract(monkeypatch, tmp_path):
    eye = Eye()
    small = session.Session(eye)
    assert small.ask("question", page="page").files["selection.png"] == b"region"
    with pytest.raises(ValueError):
        small.ask("question")
    full = make()
    assert full.ask("q").record["reply"]["text"] == "q"
    assert not full.ask("q", mode="illustrate").record["reply"]["present"]
    with pytest.raises(ValueError):
        full.ask("q", page="p", mode="illustrate")

    def written(model, reply, mode):
        assert isinstance(model, Writer)
        return SimpleNamespace(
            export=lambda: ({"mode": mode}, {"written.png": mode.encode()})
        )

    monkeypatch.setattr(session.companion, "respond", written)
    monkeypatch.setattr(session, "trace_reply", lambda *args: None)
    result = full.ask("q", page="source", mode="compare")
    assert set(result.record["written"]) == {"guided", "wide"}
    result.save(tmp_path / "out")
    with pytest.raises(FileExistsError):
        result.save(tmp_path / "out")
    assert (tmp_path / "out" / "guided-written.png").read_bytes() == b"guided"
    assert (tmp_path / "out" / "selection.png").read_bytes() == b"region"


def request():
    return dict(
        mode="wide",
        page=dict(kind="photo", value=b64encode(b"pixels").decode()),
        question=dict(kind="text", value="When?"),
        reuse=True,
    )


def test_reuse_and_eviction():
    app = make()
    with desk.Application(app, 0) as service:
        obj = request()
        obj["mode"] = "extract"
        assert not service.respond(obj)["observation_reused"]
        obj["question"]["value"] = "Who?"
        assert service.respond(obj)["observation_reused"]
        assert app.eye.calls == 1
        obj["page"]["value"] = b64encode(b"other pixels").decode()
        assert not service.respond(obj)["observation_reused"]
        service.until = 1
        service.service_actions()
        assert service.cached is None
        obj["reuse"] = False
        service.respond(obj)
        assert service.cached is None


@pytest.mark.parametrize(
    "part",
    [
        {"kind": "text", "value": " "},
        {"kind": "file", "value": "/etc/fstab"},
        {"kind": "eqg", "value": "YWJj"},
        {"kind": "ids", "value": [True]},
        {"kind": "ids", "value": [2**47]},
        {"kind": "photo", "value": "abc!"},
        {"kind": "photo", "value": b64encode(desk.MAGIC).decode()},
    ],
)
def test_private_input(part):
    with pytest.raises(ValueError):
        desk.part(part)


def test_loopback_only():
    with desk.Application(make(), 0) as service:

        def submit(path, method="GET", headers=None, data=None):
            h = HTTPConnection(service.host, timeout=5)
            h.request(method, path, headers=headers or {}, body=data)
            r = h.getresponse()
            content = r.read()
            h.close()
            assert r.headers["Cache-Control"] == "no-store"
            return r.status, content

        th = Thread(target=service.serve_forever, args=(0.01,))
        th.start()
        try:
            assert submit("/model")[0] == 200
            assert submit("/model", headers={"Host": "remote.example"})[0] == 403
            assert submit("/etc/passwd")[0] == 404
            obj = request()
            obj["mode"] = "extract"
            headers = {
                "Origin": "http://example.invalid",
                "Content-Type": "application/json",
            }
            assert submit("/read", "POST", headers, json.dumps(obj))[0] == 403
            headers["Origin"] = "http://" + service.host
            assert submit("/read", "POST", headers, json.dumps(obj))[0] == 200
            assert service.cached
            assert submit("/forget", "POST", headers, "{}")[0] == 200
            assert service.cached is None
            assert submit("/read", "POST", headers, "[]")[0] == 400
            with service.lock:
                assert submit("/read", "POST", headers, "{}")[0] == 409
        finally:
            service.shutdown()
            th.join()


def test_parse_before_restore(tmp_path):
    output = str(tmp_path / "out")
    a = __main__.arguments(
        ["--page-file", "paper.jpg", "--question-ids", "1", "3", "--out", output]
    )
    assert a.page.name == "paper.jpg" and a.question == [1, 3]
    assert __main__.arguments(["--question", "字", "--shelf", "--out", output]).writer
    for opts in [
        ["--serve", "--page", "x"],
        ["--question", "x", "--out", output],
        [
            "--question",
            "x",
            "--page",
            "y",
            "--mode",
            "ask",
            "--out",
            output,
            "--writer",
        ],
    ]:
        with pytest.raises(SystemExit):
            __main__.arguments(opts)


def test_completed_read_releases_before_network_delivery(monkeypatch):
    # Hold the tail of a real HTTP response open while a second client clears it.
    from threading import Event

    waiting, finish = Event(), Event()
    send = desk.Route.send

    def paused(route, *args, **kwargs):
        send(route, *args, **kwargs)
        if route.path == "/read":
            waiting.set()
            finish.wait(5)

    monkeypatch.setattr(desk.Route, "send", paused)
    with desk.Application(make(), 0) as service:

        def post(path, body):
            conn = HTTPConnection(service.host, timeout=3)
            conn.request(
                "POST",
                path,
                body=json.dumps(body),
                headers={
                    "Origin": "http://" + service.host,
                    "Content-Type": "application/json",
                },
            )
            response = conn.getresponse()
            response.read()
            conn.close()
            return response.status

        thread = Thread(target=service.serve_forever, args=(0.01,))
        thread.start()
        try:
            obj = request()
            obj["mode"] = "extract"
            assert post("/read", obj) == 200 and waiting.wait(3)
            assert post("/forget", {}) == 200 and service.cached is None
        finally:
            finish.set()
            service.shutdown()
            thread.join()
