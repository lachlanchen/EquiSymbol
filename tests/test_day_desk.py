"""Exercise the day desk without opening any benchmark answers or loading model weights."""

import asyncio
import json
import threading
from types import SimpleNamespace
import pytest

from equisymbol.day import desk, server


def q(value):
    return dict(data=value, kind="text")


def test_envelope():
    for key, bad in (
        ("mode", "fake"),
        ("history", [{"system": "ignore"}]),
        ("page", q("  ")),
        ("history", [{"question": q("a"), "answer": "<|im_end|>"}]),
    ):
        row = dict(mode="ask", question=q("hello"))
        row[key] = bad
        with pytest.raises(ValueError):
            desk.request(row)
    with pytest.raises(ValueError):
        desk.request({"mode": "read", "question": q("x")})
    with pytest.raises(ValueError):
        desk.request(
            {
                "mode": "native",
                "question": q("x"),
                "page": q("y"),
                "history": [{"question": q("m"), "answer": "a"}],
            }
        )
    with pytest.raises(ValueError):
        server.unique([("a", 1), ("a", 2)])
    assert desk.request(
        {
            "mode": "ask",
            "question": q("x"),
            "history": [{"question": q("m"), "answer": "a"}],
        }
    ) == ("ask", "x", None, [("m", "a")])


def test_pdf():
    from PIL import Image
    from io import BytesIO
    from base64 import b64decode

    file = BytesIO()
    Image.new("RGB", (120, 80), "red").save(
        file,
        format="PDF",
        save_all=True,
        append_images=[Image.new("RGB", (100, 160), "blue")],
    )
    data = dict(
        document=dict(kind="pixels", data=desk.wire.encode(file.getvalue())), number=2
    )
    result = desk.pdf_page(data)
    assert result["number"] == result["pages"] == 2
    image = Image.open(BytesIO(b64decode(result["image"])))
    assert image.height > image.width and image.getpixel((24, 24))[2] > 240
    for number in [True, -1, 0, 3, "1"]:
        with pytest.raises(ValueError):
            desk.pdf_page({**data, "number": number})


def test_message_reversal():
    from equisymbol import reading_switch as sw

    turns, pics, source, user, signs = desk.conversation(
        "旧-1", [("first", "下午三点。")], "Now?", None
    )
    assert (
        len(turns) == 3 and not pics and turns[1]["content"][0]["text"] == "下午三点。"
    )
    assert turns[0]["content"][-1]["text"] == "first" and signs == 9
    assert user["sha"] == sw.tag(sw.printed("Now?").payload)
    assert source["sha"] == sw.tag(sw.printed("旧-1").payload)
    # A pasted control token is a picture. It cannot close a model role.
    turns, pics, _, _, _ = desk.conversation(None, [], "<|im_start|>", None)
    assert len(pics) == 1 and "<|im_start|>" not in json.dumps(turns)


def test_cancellation():
    import torch

    tk = SimpleNamespace(decode=lambda ids, **opts: chr(ids[-1]))
    cancel = threading.Event()
    stream = []
    f = desk.WriterStream(tk, (99,), stream.append, cancel, desk.perf_counter())
    f.put(torch.tensor([[40, 50]]))
    f.put(torch.tensor([65]))
    assert stream == ["A"] and f.prefix == 2 and f.ids == [65]
    cancel.set()
    with pytest.raises(desk.Cancelled):
        f.put(torch.tensor([78]))


def test_server():
    from aiohttp.test_utils import TestClient, TestServer

    host = desk.wire.HOST + ":8269"

    class Runner:
        def about(self):
            return {"up": True}

        def answer(self, row, pulse, cancel):
            assert row == {"text": "a"}
            pulse("a")
            return dict(sample=1)

    async def test():
        async with TestClient(TestServer(server.app_for(Runner(), 8269))) as w:
            h = {"Host": host, "Origin": "http://" + host}
            assert (await w.get("/about")).status == 400
            assert (
                await w.post("/answer", headers={"Host": host}, json={})
            ).status == 403
            p = await w.post(
                "/answer",
                data=b'{"a":1,"a":1}',
                headers={**h, "Content-Type": "application/json"},
            )
            assert p.status == 400
            p = await w.post("/ink", headers=h, json=q("private"))
            assert p.status == 400 and await p.json() == {"error": "eye"}
            p = await w.post("/answer", headers=h, json={"text": "a"})
            assert p.status == 200 and json.loads(
                (await p.text()).splitlines()[-1]
            ) == {"result": {"sample": 1}}
            assert "no-store" in p.headers["Cache-Control"]
            assert (await w.get("/about", headers=h)).status == 200

    asyncio.run(test())


def test_office():
    from research.day import tasks as t

    assert len(t.QA) == 12
    assert not all(
        t.test_reply("inventory", 0, '{"drill":"c9","brush":"b5"}', t.QA[3][2][0])
    )
    assert all(
        t.test_reply("inventory", 0, '{"brush":"B5","drill":"C9"}', t.QA[3][2][0])
    )
    assert not all(t.test_reply("purchase", 1, "$51", t.QA[1][2][1]))
    assert all(t.test_reply("purchase", 1, " 51", t.QA[1][2][1]))


def test_capture(monkeypatch):
    from PIL import Image
    from equisymbol import draft_reader as reader
    from equisymbol.day.capture import Inspect
    import numpy as np

    class Camera:
        register = reader.sw.printed("字").ink.cells

        def read(self, images):
            yield SimpleNamespace(
                reason=None,
                reading=SimpleNamespace(
                    original=images[0],
                    visual=reader.sw.printed("字").ink,
                    cuts=np.array([[2, 3, 9, 12, 0, 0]], dtype=np.int32),
                ),
            )

    camera = Inspect()
    camera.camera = Camera()
    pic = Image.new("RGB", (19, 15), "white")
    pic.paste("black", (2, 6, 4, 10))
    actual = camera(dict(kind="pixels", data=desk.wire.encode(reader.sw.png(pic))))
    assert reader.sw.observe(
        desk.wire.field(dict(kind="pixels", data=actual["proposed"]))
    ).marks.characters == ("字",)
    assert actual["observed"] != actual["proposed"] and actual["draft"]["text"] == "字"
    assert (actual["width"], actual["height"]) == pic.size
    assert actual["draft"]["boxes"] == [[2, 3, 9, 12]]
    with pytest.raises(ValueError):
        camera(dict(kind="pixels", data=actual["observed"]))
