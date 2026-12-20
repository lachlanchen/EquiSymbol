"""Exercise streaming, edits and real model-state isolation using a small local trunk."""

from base64 import b64decode
from http.client import HTTPConnection
from io import BytesIO
import json
from threading import Thread
from zipfile import ZipFile

import pytest

from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import web, workspace, session as s, ink, layout, prompt

pytest_plugins = ["test_visual_dialogue_session"]


@pytest.fixture
def writer(caller, monkeypatch):
    ticks = []
    project = s.network.projector

    def deterministic(net, x):
        values = project(net, x)
        ticks.append(True)
        values[:, 19 if len(ticks) % 2 else prompt.END] = 9999
        return values

    monkeypatch.setattr(s.network, "projector", deterministic)
    monkeypatch.setattr(s.Model, "about", {"model": "fixture"}, raising=False)

    def sample(_, im):
        return layout.Page.take(im, [layout.Place((3, 3, 46, 40), 0, 0.9)])

    monkeypatch.setattr(layout, "read", sample)
    return caller


def text(x):
    return {"kind": "text", "value": x}


def picture():
    return dict(
        kind="image", value=workspace.encoded(layout.png(ink.snapshot("A red bird.")))
    )


def test_history_and_mark_receipt(writer, monkeypatch):
    room = workspace.Workspace(writer)
    events = []

    def request(op, **kw):
        return room.process(dict(op=op, revision=room.revision, **kw), events.append)

    page = request("open", page=picture())["page"]
    assert len(page["boxes"]) == 1
    packet = request("region", rect=[3, 3, 46, 40])
    f = Carrier.receive(lexicon(), b64decode(packet["file"]))
    assert len(f.ink) == 1 and len(f.unidentified) == 1
    from equisymbol.visual_dialogue.surface import partner

    book = partner().book()
    receive = type(book).receive

    def check(b, stroke):
        if b is book:
            assert events[-1]["boundary"] == stroke.boundary
            assert events[-1]["count"] == len(stroke.surface)
        return receive(b, stroke)

    monkeypatch.setattr(type(book), "receive", check)
    a = request("ask", question=text("What colour?"))
    assert a["can_follow"] and len(events) == 2
    assert not a["answer"]["typed"] and a["answer"]["question"]["image"]
    assert a["answer"]["complete"] and a["answer"]["cells"] == 1
    b = request("ask", question=text("Where?"), typed=True, follow=True)
    assert b["turn"] == 2 and b["answer"]["reused"] == a["answer"]["positions"] + 1
    name, data = room.file("reply")
    with ZipFile(BytesIO(data)) as z:
        m = json.loads(z.read("reply.json"))
        assert m["turn"] == 2 and len(m["history"]["planes"]) == 2
        assert z.read("answer.eqg") == b64decode(
            request("download", kind="output")["file"]
        )
        assert z.read("marks.png") == b64decode(b["answer"]["raw"])
    crop = request("cell", index=0)["cell"]
    assert ink.photo(b64decode(crop)).size == (43, 37)
    # Editing clears the old history, even when a replacement comes from a file.
    edit = request("edit", index=0)
    assert not edit["can_follow"] and edit["can_restore"]
    assert edit["page"]["fingerprint"] != page["fingerprint"]
    with pytest.raises(ValueError, match="follow"):
        request("ask", question=text("continue"), follow=True)
    assert request("restore")["page"]["fingerprint"] == page["fingerprint"]
    with pytest.raises(ValueError):
        request("download", kind="output")
    room.close()


def test_input_stream_and_interrupted_answer(writer):
    a = workspace.Workspace(writer)
    a.load("澄明")
    assert len(a.source().supplied) == 2
    a.edit({"index": 1, "image": picture()["value"]})
    raw = a.file("page")[1]
    assert Carrier.receive(lexicon(), raw).ink == a.source().supplied
    x = workspace.input_value(dict(kind="glyphs", value=workspace.encoded(raw)))
    a.load(x)
    a.read(dict(question=text("What is the word?")), lambda _: None)
    old = a.session.history

    def broken(_):
        raise BrokenPipeError()

    with pytest.raises(BrokenPipeError):
        a.read(dict(question=text("What else?"), follow=True), broken)
    assert a.session.history is old and a.turn == 1
    with pytest.raises(ValueError, match="changed"):
        a.process(dict(op="reset", revision=-1), broken)
    assert a.session.history is old
    a.close()


def test_loopback(writer):
    with web.Studio(0, writer) as srv:
        thread = Thread(target=srv.serve_forever)
        thread.start()
        try:

            def request(op, session="1" * 32, origin=None, **kw):
                ip = "127.0.0.1"
                client = HTTPConnection(ip, srv.server_port, timeout=15)
                client.request(
                    "POST",
                    "/turn",
                    json.dumps(dict(op=op, session=session, **kw)),
                    {
                        "Content-Type": "application/json",
                        "Origin": origin or f"http://{ip}:{srv.server_port}",
                    },
                )
                reply = client.getresponse()
                saved = [json.loads(z) for z in reply.read().splitlines()]
                client.close()
                return reply.status, saved

            assert request("hello", origin="https://example.org")[0] == 403
            assert request("hello")[1][-1]["model"]["model"] == "fixture"
            assert request("hello", "2" * 32)[1][-1]["revision"] == 0
            status, body = request("ask", revision=0, question=picture())
            assert status == 200 and [o["event"] for o in body] == [
                "mark",
                "mark",
                "done",
            ]
            assert body[-1]["turn"] == 1
            assert (
                request(
                    "ask", "2" * 32, revision=0, question=text("Next?"), follow=True
                )[1][-1]["event"]
                == "error"
            )
            assert request("leave")[1][-1]["closed"]
            assert (
                request("ask", revision=1, question=text("Hello"))[1][-1]["event"]
                == "error"
            )
        finally:
            srv.shutdown()
            thread.join()
