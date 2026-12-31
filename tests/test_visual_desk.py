"""Transport and page-boundary fixtures. No prediction, answer key or training weights."""

import asyncio
from base64 import b64decode
from hashlib import sha256
import json
from types import SimpleNamespace
from threading import Event
import pytest
from aiohttp.test_utils import TestServer, TestClient
from radial.stream_folio import Folio, Glyph
from equisymbol.day import workbook as w, visual
from equisymbol.day.desk import Cancelled, BadInput


def make(txt):
    return dict(kind="text", data=txt)


def row(**args):
    return dict(
        dict(
            mode="lens",
            reader="cited",
            page=make("one\ntwo"),
            question=make("Q"),
            previous=None,
        ),
        **args,
    )


def test_complete_inputs():
    assert w.inputs(row()) == (("text", "one two"), ("text", "Q"), None)
    assert len(w.inputs(row(page=make("語" * 4096)))[0][1]) == 4096
    for name, value in [
        ("mode", "chat"),
        ("previous", make("prior")),
        ("page", make(" ")),
        ("question", make("Q" * 257)),
        ("page", make("a" * 4097)),
        ("reader", "unregistered"),
        ("gold", make("yes")),
        ("page", dict(kind="ids", data="[true]")),
        ("page", dict(kind="ids", data="[1.0]")),
        ("question", dict(kind="pixels", data="/////==")),
    ]:
        with pytest.raises(BadInput):
            w.inputs(row(**{name: value}))


def unknown():
    return Glyph(12, 9, b"".join(bytes((k % 255, 31, 11, 255)) for k in range(108)))


def test_opaque_return_is_reusable_in_both_fields():
    r = w.Record()
    f = Folio((unknown(),))
    ref = r.add("answer", f)
    assert ref["unidentified"] == 1 and ref["addresses"] is ref["text"] is None
    assert Folio.read(b64decode(r.blobs[ref["framed"]])) == f
    eqg = dict(kind="pixels", data=r.blobs[ref["packet"]])
    assert w.inputs(row(page=eqg, question=eqg, previous=eqg)) == (
        ("glyphs", f),
        ("glyphs", f),
        f,
    )
    for k, v in r.blobs.items():
        assert k == sha256(b64decode(v)).hexdigest()
    with pytest.raises(ArithmeticError):
        r.add("answer", f)


def test_wrong_ink_and_separate_source():
    f = Folio((unknown(), unknown()))

    class Field:
        def stream(self, start, stop):
            return Folio(f.cells[start:stop])

        def __len__(self):
            return len(f)

    a = SimpleNamespace(original=Field())
    r = w.Record()
    assert r.span(a, 1, 2, "quote", source=Folio(f.cells[1:]))["stop"] == 2
    for i, j in [(-1, 1), (2, 2), (1, 3), (1, 0)]:
        with pytest.raises(ArithmeticError):
            r.span(a, i, j, "quote")
    with pytest.raises(ArithmeticError):
        r.span(a, 0, 1, "quote", source=f)


def test_cache_is_single_and_reader_is_explicit(monkeypatch):
    def open_one(key):
        if key == "none":
            raise ValueError()
        return object()

    monkeypatch.setattr(w, "restore", open_one)
    d = w.Desk()
    assert d.load("cited")
    old = d.engine
    assert not d.load("cited") and d.engine is old
    with pytest.raises(ValueError):
        d.load("none")
    assert d.engine is d.key is None
    cancel = Event()
    cancel.set()
    with pytest.raises(Cancelled):
        d.answer(row(), cancel=cancel)

    class Other:
        size = revision = "mock"
        lock = Event()
        core = None

        def answer(self, request, *_):
            return request

    mixed = w.Desk(Other())
    assert mixed.answer({"mode": "ask"}) == {"mode": "ask"}


def test_shadow_controls_cannot_be_shadowed_by_svg_symbols():
    import re

    ids = re.findall(r'\bid="([^"]+)"', (visual.HERE / "lens.html").read_text())
    assert len(ids) == len(set(ids))
    assert {"copy", "reset", "submit", "focus-panel", "leaf", "leafnote"}.issubset(ids)


def test_browser_boundary():
    async def test():
        app = visual.application(w.Desk(), 8269)
        async with TestClient(TestServer(app)) as client:
            host = {"Host": "127.0.0.1:8269"}
            origin = {**host, "Origin": "http://127.0.0.1:8269"}
            assert (await client.get("/")).status == 400
            for path in ["/", "/lens.css", "/lens.js", "/leaf.js", "/example", "/about"]:
                res = await client.get(path, headers=host)
                assert res.status == 200 and res.headers["Cache-Control"] == "no-store"
                assert "default-src 'none'" in res.headers["Content-Security-Policy"]
                if path == "/":
                    body = await res.text()
                    for src in ('src="/lens.js"', 'src="/leaf.js"'):
                        assert body.count(src) == 1
                if path == "/example":
                    x = await res.json()
                    assert set(x) == {"page", "first", "next"}
                    for k in x.values():
                        assert set(k) == {"field", "preview"} and set(k["field"]) == {
                            "kind",
                            "data",
                        }
            assert (
                await client.post("/answer", headers=host, json=row())
            ).status == 403
            res = await client.post(
                "/answer", headers=origin, json=row(page=make("a" * 4097))
            )
            assert json.loads(await res.text()) == dict(error="page")

    asyncio.run(test())


def test_subsequence_selects_physical_marks_only():
    r = w.Record()
    a = unknown()
    b = Glyph(7, 5, b"\x0a\x02\x03\xff" * 35)
    ref = r.add("page", Folio((a, b, a)))
    field = dict(kind="pixels", data=r.blobs[ref["packet"]])
    request = dict(mode="cut", packet=field, start=1, stop=2)
    desk = w.Desk()
    result = desk.answer(request)
    assert desk.engine is None and result["from_packet"] == ref["packet"]
    fresh = dict(kind="pixels", data=result["blobs"][result["strip"]["packet"]])
    assert w.inputs(row(question=fresh))[1] == ("glyphs", Folio((b,)))
    for key, x in [
        ("start", -1),
        ("start", True),
        ("stop", 4),
        ("stop", 1),
        ("start", 1.0),
        ("packet", make("test")),
    ]:
        with pytest.raises(BadInput):
            desk.answer({**request, key: x})


def test_book_rotations_preserve_exact_private_drawings():
    from equisymbol.day import drawings
    from equisymbol.visual_dialogue.plates import unturn
    from radial.stream_routing import orient
    from radial.stream_folio import png
    from PIL import Image

    base = Image.new("RGB", (76, 44), "white")
    boxes = [[3, 7, 19, 29], [39, 12, 61, 41]]
    for x in range(base.width):
        for y in range(base.height):
            base.putpixel((x, y), (x, y, (x + 6 * y) % 256))
    for turn in range(4):
        upright = orient(base, turn)
        rt = drawings.oriented_boxes(boxes, base.size, turn)
        assert [unturn(row, upright.size, turn) for row in rt] == boxes
        ink = Folio(tuple(Glyph.from_image(upright.crop(q)) for q in rt))
        ref = w.Record()
        wanted = ref.add("answer", ink)
        files = {
            "history.eqg": b64decode(ref.blobs[wanted["packet"]]),
            "history.png": b64decode(ref.blobs[wanted["png"]]),
            "original.png": png(base),
            "question.png": png(base.crop(boxes[0])),
        }
        raw = SimpleNamespace(
            files=files,
            record=dict(
                selection=dict(status="ready"),
                source=dict(
                    items=[
                        dict(box=box, sha=g.digest) for box, g in zip(boxes, ink.cells)
                    ],
                    turns=turn,
                    key=ink.fingerprint,
                ),
                sha256={k: sha256(v).hexdigest() for k, v in files.items()},
                boxes=wanted["boxes"],
                request=dict(nominated="B"),
                citation=dict(id="x", name="A", number=1, count=7, original="p"),
            ),
        )
        public = w.Record()
        report = drawings.to_reader(raw, public)
        assert report["turns"] == turn and public.strips["answer"] == wanted
        assert public.strips["page"]["packet"] == wanted["packet"]
        assert report["raw_boxes"] == boxes and public.strips["page"]["boxes"] == rt
        files["original.png"] = b"corrupt"
        with pytest.raises(ArithmeticError):
            drawings.to_reader(raw, w.Record())
    with pytest.raises(ValueError):
        drawings.oriented_boxes([[0, 0, 77, 11]], base.size, 0)
    with pytest.raises(ValueError):
        drawings.oriented_boxes(boxes, base.size, 4)


def test_visible_page_bytes_only(tmp_path):
    from equisymbol.immediate import encode
    from equisymbol.glyphs import PDFPage
    import pymupdf

    f = tmp_path / "script.pdf"
    with pymupdf.open() as doc:
        doc.new_page(width=114, height=50)
        p = doc.new_page(width=121, height=55)
        p.insert_text((5, 20), "Seen")
        p.insert_text((5, 40), "Invisible", render_mode=3)
        doc.save(f)

    ref, meta = PDFPage(f, 2).raster()
    wire = dict(
        mode="raster",
        document=dict(kind="pixels", data=encode(f.read_bytes())),
        number=2,
    )

    async def test():
        d = w.Desk()
        async with TestClient(TestServer(visual.application(d, 8269))) as client:
            host = {"Host": "127.0.0.1:8269"}
            assert (await client.post("/answer", headers=host, json=wire)).status == 403

            async def post(**changes):
                res = await client.post(
                    "/answer",
                    headers={**host, "Origin": "http://127.0.0.1:8269"},
                    json={**wire, **changes},
                )
                assert res.status == 200 and res.headers["Cache-Control"] == "no-store"
                return json.loads(await res.text())

            for n in [True, 0, 3, "1", 1.5]:
                assert await post(number=n) == {"error": "pdf"}
            assert await post(extra=0) == {"error": "pdf"}
            assert await post(document=make(str(f))) == {"error": "pdf"}
            assert await post(document=dict(kind="pixels", data=encode(b"broken"))) == {
                "error": "pdf"
            }
            msg = await post()
            assert msg == {"result": {"image": encode(ref), "info": meta}}
            assert meta["width"] == 242 and meta["height"] == 110
            assert d.engine is None

    asyncio.run(test())
