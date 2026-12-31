"""Small transport, geometry and failure checks. No evaluation pages."""

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest
from equisymbol.day import files, papers


def field(text):
    return dict(kind="text", data=text)


def example():
    import pymupdf as fitz

    with fitz.open() as doc:
        page = doc.new_page(width=300, height=130)
        page.insert_text((17, 20), "Oranges 75 and 125", fontsize=14)
        doc.new_page(width=300, height=130)
        return dict(kind="pixels", data=files.wire.encode(doc.tobytes()))


def test_envelope():
    src = example()
    for n in [1.0, True, 0, -1, None, ""]:
        with pytest.raises(files.BadInput):
            files.unpack(dict(action="open", document=src, number=n))
    for r in [
        dict(action="open", number=1, path="/tmp"),
        dict(action="find", number=1, question=field("a")),
        dict(action="calculate", number=1),
        dict(action="find", question=field("a" * 257)),
    ]:
        with pytest.raises(files.BadInput):
            files.unpack(dict(document=src, **r))
    with pytest.raises(files.BadInput):
        files.inspect_pdf(files.wire.field(src), "open", 3)


def test_read():
    from equisymbol import reading_switch as sw

    src = example()
    a, b = [
        files.work(
            None,
            dict(document=src, number=n, action="open"),
            None,
            None,
            arithmetic="both",
        )
        for n in (1, 2)
    ]
    assert a["pages"] == 2 and a["number"] == 1 and a["pdf"] == b["pdf"]
    assert a["render"]["rgb"] != b["render"]["rgb"] and not b["marks"]
    m = a["marks"]
    raw = files.wire.field(dict(kind="pixels", data=m["eqg"]))
    assert files.pdf.key(raw) == m["sha"]
    packet = sw.observe(raw).marks
    assert (
        packet is not None and len(packet.ink) == len(m["boxes"]) == len(m["lines"]) > 4
    )
    assert packet.unidentified


def test_calculation(monkeypatch):
    from equisymbol import reading_switch as sw

    desk = SimpleNamespace(
        size="8b",
        core=SimpleNamespace(companion=object()),
        revision="test",
        lock=threading.Lock(),
    )
    query = dict(
        document=example(),
        number=1,
        action="calculate",
        question=field("How many altogether?"),
    )
    returned = sw.printed("75+125 | none")

    def response(owner, q, pic, p):
        assert owner is desk.core.companion and desk.lock.locked() and pic.width > 32
        assert sw.spelling(q) == query["question"]["data"] and p
        return sw.Reply("general", "eos", returned)

    monkeypatch.setattr(files.calc, "invoke", response)
    r = files.work(desk, query, None, None, arithmetic="both")
    x = r["calculation"]["result"]
    assert x["traced"] and x["rounded"] == "200"
    assert r["images"]["answer"]["eqg"] == files.wire.encode(returned.payload)
    monkeypatch.setattr(
        files.calc, "invoke", lambda *a: sw.Reply("general", "limit", returned)
    )
    r = files.work(desk, query, None, None, arithmetic="expression")
    assert r["calculation"] == {"status": "unfinished"}
    desk.size = "native"
    with pytest.raises(files.BadInput):
        files.work(desk, query, None, None, arithmetic="expression")


def test_cancel(monkeypatch):
    from equisymbol.day.desk import Cancelled

    query = dict(document=example(), action="find", question=field("How many?"))
    flag = threading.Event()

    def rank(raw, q, tick):
        tick(1, 2)
        tick(2, 2)
        pytest.fail("continued after stopping")

    monkeypatch.setattr(files, "rank", rank)
    with pytest.raises(Cancelled):
        files.work(None, query, lambda status: flag.set(), flag, arithmetic="both")


def test_network(monkeypatch):
    from aiohttp.test_utils import TestClient, TestServer

    hold = threading.Event()

    def fake(owner, row, pulse, token, **options):
        pulse({"at": 1, "count": 2})
        assert hold.wait(timeout=3)
        return dict(action="find", summary=None)

    monkeypatch.setattr(files, "work", fake)

    async def run():
        host = files.wire.HOST + ":8269"
        h = {"Host": host, "Origin": "http://" + host}
        app = papers.extend(SimpleNamespace(about=lambda: dict(native="Engine")), 8269)
        async with TestClient(TestServer(app)) as api:
            r = await api.get("/", headers=h)
            body = await r.text()
            assert r.status == 200 and body.index("/day.js") < body.index("/files.js")
            assert "no-store" in r.headers["Cache-Control"]
            assert (await api.get("/files.js")).status == 400
            assert (await api.get("/files.js", headers=h)).status == 200
            assert (
                await api.post("/files", json={}, headers={"Host": host})
            ).status == 403
            assert (
                await api.post(
                    "/files", json={}, headers={**h, "Origin": "https://example.org"}
                )
            ).status == 403
            r = await api.post("/files", json={}, headers=h)
            assert json.loads(await r.content.readline())["progress"]["at"] == 1
            for svc in ("/page", "/answer", "/files"):
                assert (await api.post(svc, json={}, headers=h)).status == 409
            hold.set()
            assert json.loads(await r.content.readline())["result"]["action"] == "find"
            assert await r.read() == b""
            assert (await (await api.get("/about", headers=h)).json())[
                "files"
            ] == papers.POLICY

    asyncio.run(run())
