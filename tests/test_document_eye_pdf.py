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


def example_pdf():
    pytest.importorskip("pypdfium2")
    a, b = pictures()
    file = io.BytesIO()
    a.save(file, format="PDF", save_all=True, append_images=[b], resolution=84)
    return file.getvalue()


def test_verified_directory(monkeypatch, tmp_path):
    book = example_pdf()
    reader = model(monkeypatch)
    file = tmp_path / "source.pdf"
    file.write_bytes(book)
    cache = tmp_path / "source.eqbook"
    fresh = reader.page(file)
    built = reader.page(file, cache=cache)
    assert not built.views and not built.directory["restored"]
    assert not cache.stat().st_mode & 0o077
    assert reader.eye.camera.calls == 4
    again = reader.page(file, cache=cache)
    assert reader.eye.camera.calls == 4
    assert again.directory["restored"]
    assert (fresh.index.codes == again.index.codes).all()
    assert again.directory["directory_sha256"] == built.directory["directory_sha256"]
    for q in ("甲", "乙"):
        x, y = (reader.ask(q, page=obj) for obj in (fresh, again))
        assert x.files == y.files
        assert x.record["volume"]["scores"] == y.record["volume"]["scores"]
    assert reader.eye.camera.calls == 6
    raw = cache.read_bytes()
    with pytest.raises(ValueError, match="different"):
        reader.page(book + b" ", cache=cache)
    reader.eye.stamp = "another model"
    with pytest.raises(ValueError, match="different"):
        reader.page(book, cache=cache)
    reader.eye.stamp = "test"
    assert raw == cache.read_bytes()
    for bad in (raw[2:], raw[:80], raw + b" ", raw[:-1] + bytes([raw[-1] ^ 1])):
        cache.write_bytes(bad)
        with pytest.raises(ValueError):
            reader.page(book, cache=cache)
        assert cache.read_bytes() == bad
    other = tmp_path / "symlink"
    other.symlink_to(cache)
    with pytest.raises(ValueError):
        reader.page(book, cache=other)


def test_bound_large_book(monkeypatch):
    # Lower simulated workspace to exercise both compact indexing and address overflow.
    monkeypatch.setattr(library, "KEEP", 1)
    doc = example_pdf()
    app = model(monkeypatch)
    a = app.page(doc)
    assert a.directory is not None and not a.views
    assert a.directory["original_bytes"] == 2 * (4 + observe.CHANNELS) * 4
    assert app.ask("甲", page=a).record["volume"]["selected"] == 2
    monkeypatch.setattr(library.ix, "MAX_CURSOR", 5)
    with pytest.raises(ValueError, match="23-bit"):
        app.page(doc)
    # The generator yielded while holding the native PDF lock. A later
    # browser request, which runs on another thread, must still work.
    from concurrent.futures import ThreadPoolExecutor

    def available():
        with_lock = library.PDF_LOCK.acquire(timeout=0.4)
        if with_lock:
            library.PDF_LOCK.release()
        return with_lock

    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(available).result()


def test_binary_route(monkeypatch):
    from http.client import HTTPConnection
    import json
    from threading import Thread
    from equisymbol.document_eye.desk import Application

    reader = model(monkeypatch)
    pdf = example_pdf()
    with Application(reader, 0) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()

        def post(body, origin=None, mime="application/octet-stream"):
            h = HTTPConnection(server.host, timeout=5)
            try:
                h.request(
                    "POST",
                    "/book",
                    body=body,
                    headers={
                        "Origin": origin or "http://" + server.host,
                        "Content-Type": mime,
                    },
                )
                r = h.getresponse()
                return r.status, json.loads(r.read())
            finally:
                h.close()

        try:

            def form(q, **kw):
                meta = json.dumps(
                    dict(
                        mode="extract",
                        question=dict(kind="text", value=q),
                        reuse=True,
                        **kw,
                    ),
                    ensure_ascii=False,
                ).encode()
                return len(meta).to_bytes(4, "big") + meta + pdf

            first = form("甲")
            for body in (
                b"abc",
                b"\x00\x00\x00\x00" + first,
                first[: -len(pdf)] + b"wrong",
                form("甲", page=None),
            ):
                assert post(body)[0] == 400
            assert post(first, "http://other.example")[0] == 403
            assert post(first, mime="application/json")[0] == 403
            for i, q in enumerate(("甲", "乙")):
                code, payload = post(form(q))
                assert code == 200 and payload["observation_reused"] == bool(i)
                assert payload["record"]["volume"]["selected"] == 2 - i
                assert reader.eye.camera.calls == 2
        finally:
            server.shutdown()
            thread.join()
