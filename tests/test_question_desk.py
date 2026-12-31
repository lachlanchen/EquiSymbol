"""The question composer must be lossless on ink the reader cannot transcribe."""

import asyncio
from base64 import b64encode, b64decode
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import pytest
from aiohttp.test_utils import TestClient, TestServer
from equisymbol.day.questions import BadInput, Desk, application, assets
from equisymbol.linked_question import packet, marks
from radial.stream_folio import Folio, Glyph


def wire(cells):
    return dict(kind="pixels", data=b64encode(packet(cells)).decode("ascii"))


def request():
    return dict(mode="insert", before="Units in ", after="?", strip=wire(marks("2010")))


def test_reply_without_text_is_one_cell():
    unknown = Glyph(2, 1, bytes.fromhex("6a0d20ff00faeaff"))
    mid = Folio((unknown, *marks("水").cells))
    row = dict(request(), strip=wire(mid))
    desk = Desk()
    data = desk.answer(row)
    assert (data["start"], data["stop"]) == (9, 11)
    assert data["centre"]["text"] is None
    assert data["strip"]["text"] is None
    assert data["from_packet"] == sha256(packet(mid)).hexdigest()
    assert desk.key is desk.engine is None
    q = b64decode(data["blobs"][data["strip"]["packet"]])
    assert marks(q).cells == marks("Units in ").cells + mid.cells + marks("?").cells
    for pin, content in data["blobs"].items():
        assert sha256(b64decode(content, validate=True)).hexdigest() == pin


def test_within_limit_and_foreign_fields_rejected():
    desk = Desk()
    row = dict(request(), before="A" * 251)
    assert desk.answer(row)["strip"]["marks"] == 256
    for x in (
        dict(before="A" * 252),
        dict(strip=dict(kind="text", data="2010")),
        dict(strip=dict(kind="pixels", data="%%%%")),
        dict(strip=dict(kind="pixels", data="QUJD")),
        dict(answer_text="2010"),
        dict(after=2),
        dict(before="\ud800"),
    ):
        with pytest.raises(BadInput):
            desk.answer(dict(row, **x))
    assert desk.engine is None


def test_derived_reader_includes_composer():
    script, dialog, css = assets()
    assert script.count("composer.sync(") == 1
    assert script.count("const composer =") == 1
    assert 'id="composer"' in dialog and "#apply-join" in css
    assert "innerHTML" not in Path("equisymbol/day/static/composer.js").read_text()
    subprocess.run(["node", "--check"], input=script, text=True, check=True)


def test_same_host_body_and_result():
    async def one():
        app = application(Desk(), 8307)
        async with TestClient(TestServer(app)) as client:
            host = {"Host": "127.0.0.1:8307"}
            bad = await client.post("/answer", json=request(), headers=host)
            assert bad.status == 403
            page = await client.get("/", headers=host)
            assert page.status == 200 and 'id="composer"' in (await page.text())
            assert page.headers["Cache-Control"] == "no-store"
            loaded = await client.get("/lens.js", headers=host)
            assert loaded.status == 200 and "composer.sync(" in (await loaded.text())
            good = await client.post(
                "/answer",
                json=request(),
                headers={**host, "Origin": "http://127.0.0.1:8307"},
            )
            assert good.status == 200
            data = json.loads(await good.text())["result"]
            assert data["strip"]["text"] == "Units in 2010?"

    asyncio.run(one())


def test_one_browser_for_native_reading_and_optional_writer():
    from threading import Lock
    from types import SimpleNamespace

    other = SimpleNamespace(
        size="8b",
        revision="fixture",
        lock=Lock(),
        core=None,
        about=lambda: dict(writer="8b"),
    )
    desk = Desk(other)
    assert desk.other is other and desk.lock is other.lock

    async def one():
        async with TestClient(TestServer(application(desk, 8307))) as client:
            host = {"Host": "127.0.0.1:8307"}
            page = await client.get("/", headers=host)
            text = await page.text()
            assert page.status == 200 and text.count('id="composer"') == 1
            assert 'src="/files.js"' in text and 'src="/lens.js"' in text
            about = await client.get("/about", headers=host)
            data = await about.json()
            assert (
                data["lens"]["readers"]["values"]
                and data["files"]
                and data["writer"] == "8b"
            )
            bad = await client.post("/answer", json=request(), headers=host)
            assert bad.status == 403
            reply = await client.post(
                "/answer",
                json=request(),
                headers={**host, "Origin": "http://127.0.0.1:8307"},
            )
            assert (
                json.loads(await reply.text())["result"]["strip"]["text"]
                == "Units in 2010?"
            )
            assert desk.engine is None

    asyncio.run(one())
