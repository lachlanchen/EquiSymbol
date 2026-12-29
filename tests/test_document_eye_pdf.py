"""A fresh PDF and an editable folder use exactly their rendered ink."""

import io
import numpy as np
import pytest
from PIL import Image
from equisymbol.document_eye import runtime, library, pages, observe, session
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier


class Camera:
    calls = 0

    def page(self, pic):
        self.calls += 1
        direction = int(pic.getpixel((9, 9))[0] > 127)
        frame = np.array([[10, 10, 12, 16]], np.float32)
        return observe.View(pic.size, frame, observe.sharp([direction]), 1)

    def cells(self, images):
        return observe.sharp([int(im.getpixel((3, 3))[0] > 127) for im in images])


class Eye(runtime.Reader):
    @property
    def about(self):
        return dict(release=self.stamp)


def model(monkeypatch):
    shapes = {pages.bitmap("甲"): 1, pages.bitmap("乙"): 0}
    eye = Eye(Camera(), None, shapes, ["乙", "甲"], "test")
    monkeypatch.setattr(
        runtime.answer, "readout", lambda obj, p, q: np.ones((len(p), 15), np.float32)
    )
    monkeypatch.setattr(
        runtime.answer, "select", lambda v, flag: dict(grid=np.array([0]))
    )
    monkeypatch.setattr(library, "weights", lambda *args, **kwargs: ({}, None))
    return session.Session(eye)


def pictures():
    return [Image.new("RGB", (32, 45), rgb) for rgb in ("#16a8f5", "#e48011")]


def test_only_rendered_pixels(monkeypatch):
    pytest.importorskip("pypdfium2")
    a, b = pictures()
    file = io.BytesIO()
    a.save(file, format="PDF", save_all=True, append_images=[b], resolution=84)
    desk = model(monkeypatch)
    doc = desk.page(file.getvalue())
    assert len(doc.views) == desk.eye.camera.calls == 2
    for q, n in (("甲", 2), ("乙", 1)):
        reply = desk.ask(q, page=doc)
        meta = reply.record["volume"]
        assert (
            meta["selected"] == n and meta["method"] == "bigram" and meta["ties"] == 1
        )
        assert Carrier.receive(lexicon(), reply.files["answer.eqg"]).ink == doc.page(
            n - 1
        ).take([0])
        assert desk.eye.camera.calls == 2
    with pytest.raises(ValueError):
        desk.page(b"%PDF-broken")
    with pytest.raises(ValueError):
        desk.page(b"%PDF-broken" + b"0" * library.PDF_MAX)


def test_folder_changes(monkeypatch, tmp_path):
    a, b = pictures()
    a.save(tmp_path / "a.png")
    b.save(tmp_path / "b.png")
    desk = model(monkeypatch)
    volume = desk.page(tmp_path)
    assert desk.ask("甲", page=volume).record["volume"]["order"] == [2, 1]
    a.save(tmp_path / "b.png")
    with pytest.raises(ValueError, match="changed"):
        desk.ask("甲", page=volume)
    desk.eye.stamp = "not original"
    with pytest.raises(ValueError, match="differ"):
        desk.ask("乙", page=volume)
