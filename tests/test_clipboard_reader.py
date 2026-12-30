"""Bounded input and transport tests. The live command check uses real weights instead."""

import asyncio
import runpy
import pytest
from aiohttp.test_utils import TestClient, TestServer
from equisymbol import immediate as app


def test_bytes():
    assert app.field({"kind": "text", "data": "读\n本"}) == "读\n本"
    assert app.field({"kind": "ids", "data": "[1,2,3]"}) == [1, 2, 3]
    assert app.field({"kind": "pixels", "data": app.encode(b"abc")}) == b"abc"


@pytest.mark.parametrize(
    "value",
    [
        {"kind": "text", "data": "\u3000"},
        {"kind": "text", "data": "x" * 8193},
        {"kind": "path", "data": "page.png"},
        {"kind": "ids", "data": "[true]"},
        {"kind": "ids", "data": "[4.2]"},
        {"kind": "ids", "data": "[]"},
        {"kind": "ids", "data": "[-1]"},
        {"kind": "pixels", "data": "-??"},
        {"kind": "pixels", "data": None},
    ],
)
def test_bad(value):
    with pytest.raises(ValueError):
        app.field(value)


def test_surface(tmp_path, monkeypatch):
    fn = runpy.run_path("tools/ilm-open")["main"]
    cmd = []

    def start(c, b):
        cmd.append(c)
        assert not b
        return 49

    monkeypatch.setitem(fn.__globals__, "foreground", start)
    monkeypatch.chdir(tmp_path)
    assert fn(["--quick", "--cpu", "--url-only"]) == 49
    assert cmd[0][-1] == "--cpu" and "equisymbol.immediate" in cmd[0][-3]


def test_local_http():
    async def check():
        seen = []

        def call(engine, item):
            seen.append(item)
            x = app.field(item["page"])
            if x == "bad":
                raise ValueError("No private text in message")
            return dict(accepted=x)

        holder = TestServer(app.server(None, cpu=True, port=8269, handle=call))
        async with TestClient(holder, headers={"Host": "127.0.0.1:8269"}) as client:
            for name in app.CONTENT:
                r = await client.get(name)
                assert r.status == 200 and r.headers["Cache-Control"] == "no-store"
                assert "frame-ancestors 'none'" in r.headers["Content-Security-Policy"]
                assert await r.read()
            assert (await (await client.get("/room")).json())["about"]["cpu"]
            pl = {"page": {"kind": "text", "data": "a"}}
            origin = {"Origin": "http://127.0.0.1:8269"}
            assert (await client.post("/reading", json=pl)).status == 403
            assert (
                await client.post(
                    "/reading", json=pl, headers={**origin, "Host": "localhost"}
                )
            ).status == 400
            assert (
                await client.post("/reading", data="a", headers=origin)
            ).status == 403
            assert not seen
            assert (
                await (await client.post("/reading", json=pl, headers=origin)).json()
            ) == {"accepted": "a"}
            pl["page"]["data"] = "bad"
            r = await client.post("/reading", json=pl, headers=origin)
            assert r.status == 400 and await r.json() == {"error": "input"}
            assert len(seen) == 2

    asyncio.run(check())
