from io import BytesIO
from types import SimpleNamespace

from PIL import Image
import numpy as np
import pytest

import ilm_client as client
from equisymbol.document_eye import desk, room, till
from equisymbol.visual_dialogue import receipts
from radial.stream_folio import png


class Model:
    condition = "outside"
    pins = till.api.PAST

    def __init__(self):
        self.printer = receipts.Printer()

    def page(self, page):
        v = np.zeros(125 + 24 * 44, np.float32)
        self.last = page.size
        v[2 * 25 + 2] = 0.4
        row = v[125:].reshape(24, 44)[1]
        row[:4] = (0.18, 0.12, 0.71, 0.83)
        row[4:10] = [2, 0, 2, 11, 1, 3]
        return self.printer.form(page, v, False)


def test_complete_evidence_and_client_checks():
    im = Image.new("RGB", (200, 100), "white")
    m = Model()
    result = till.pack(m, im, "image", m.page(im), {})
    data = desk.encode(result) | dict(seconds=0.1)
    r = client._checked(data)
    assert r.glyphs and r.picture and r.complete
    assert r.summary()["amounts"] == dict(
        subtotal=None, tax=None, total="11.02", cash=None, change=None
    )
    assert r.record["fields"][2]["range"] == [2, 7]
    assert Image.open(BytesIO(r.files["total-source.png"])).size == (106, 72)
    r.record["paths"][1][1] = 2
    with pytest.raises(client.ReadingError):
        client._checked(data)


def test_photo_and_resets():
    image = Image.new("RGB", (200, 100), "red")
    src = png(image)
    page, kind = till.plane(src)
    assert kind == "image" and image.tobytes() == page.tobytes()
    for bad in (src[:20], b"", b"%PDF-", b"eqglyph", ("invalid",), 12, "12"):
        with pytest.raises(ValueError):
            till.plane(bad)
    w = room.Workspace(SimpleNamespace(writer=None, about={}))
    assert not w.features()["receipt"]
    with pytest.raises(ValueError):
        w.amounts(src)
    w.ticket = "unrelated"
    m = Model()
    w.till = lambda data: till.pack(m, page, kind, m.page(page), {})
    r = w.amounts(src)
    assert r["continuation"] is None and w.ticket is None and w.features()["receipt"]


def test_one_image_only(monkeypatch):
    r = client.Reader()
    monkeypatch.setattr(r, "_turn", lambda row: row)
    assert r.receipt(b"Photo")["room"] == "receipt"
    assert r.receipt(b"EQPpos01xx")["page"]["kind"] == "eqp"
    for k in (b"eqglyph\x01", b"%PDF-", "not a file", [1, 2, 3]):
        with pytest.raises(ValueError):
            r.receipt(k)
