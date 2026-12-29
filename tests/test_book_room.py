"""Small fixtures. No checkpoints, collections or private book files required."""

from http.client import HTTPConnection
from threading import Thread
from types import SimpleNamespace as NS
import json

import numpy as np
from PIL import Image
import pytest
from equisymbol.document_eye import books, pages, index, shelf


def marks(*letters):
    return np.asarray([[letter, -1, -1, -1, -1, 1, 0, 0, 0, 0] for letter in letters])


def make(tmp_path):
    def volume(name, symbols):
        source = tmp_path / (name + ".png")
        img = Image.new("RGB", (16, 20), (symbols[0], 3, 10))
        img.save(source)
        return NS(
            stamp="1",
            pin=None,
            method="bigram",
            models={},
            identities=(pages.identity(img),),
            data=(source,),
            index=index.Index.build([marks(*symbols)]),
        )

    first, second = volume("first", [3, 4]), volume("second", [5, 8])
    eye = NS(stamp="1", question=lambda q: NS(key="opaque", view=NS(marks=marks(5, 8))))
    net = NS(eye=eye, modes=("extract",), about=dict(writer=None, modes=["extract"]))
    return books.Collection(net, shelf.Shelf([("A", first), ("B", second)]))


def test_requests(tmp_path):
    service = make(tmp_path)
    assert service.contents()["pages"] == 2
    answer = service.request(
        dict(library="search", question=dict(kind="text", value="word"), book=None)
    )
    assert answer["results"][0]["book"] == "B"
    assert answer["pages"] == 2 and "question" not in answer
    preview = service.request(dict(library="image", page=1, book="B"))
    assert preview["png"] and preview["source"] == answer["results"][0]["rgb"]
    for i in ("1", True, {}, -1, 0, 1.1, 2):
        with pytest.raises((TypeError, ValueError)):
            service.request(dict(library="image", page=i, book="B"))
    with pytest.raises(KeyError):
        service.request(dict(library="image", page=1, book="../private"))
    with pytest.raises((ValueError, KeyError)):
        service.request(dict(library="contents", path="/home"))
    Image.new("RGB", (16, 20), "blue").save(tmp_path / "first.png")
    with pytest.raises(ArithmeticError):
        service.request(dict(library="image", page=1, book="A"))


def test_permissions(tmp_path):
    room = make(tmp_path)
    with books.App(room, 0) as app:
        thread = Thread(target=app.serve_forever, daemon=True)
        thread.start()
        try:

            def http(path, method="GET", body=None, **headers):
                con = HTTPConnection("127.0.0.1", app.server_port, timeout=5)
                try:
                    con.request(method, path, body=body, headers=headers)
                    res = con.getresponse()
                    return res.status, res.read()
                finally:
                    con.close()

            for location in (
                "/",
                "/books.css",
                "/books.js",
                "/desk",
                "/desk.css",
                "/desk.js",
                "/model",
            ):
                assert http(location)[0] == 200
            assert (
                http("/private.pdf")[0] == 404
                and http("/", Host="example.org")[0] == 403
            )
            h = {"Content-Type": "application/json", "Origin": "http://" + app.host}
            q = '{"library":"contents"}'
            assert http("/read", "POST", q)[0] == 403
            assert (
                http("/read", "POST", q, **(h | {"Origin": "http://example.org"}))[0]
                == 403
            )
            status, body = http("/read", "POST", q, **h)
            assert status == 200 and json.loads(body)["pages"] == 2
            assert (
                http(
                    "/read", "POST", '{"library":"image","book":"../bad","page":1}', **h
                )[0]
                == 400
            )
        finally:
            app.shutdown()
            thread.join(5)
            assert not thread.is_alive()


def test_matching_edition_without_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(books, "HOME", tmp_path)
    monkeypatch.setattr(books, "RELEASE", tmp_path / "books.json")
    pdf = tmp_path / "Example.pdf"
    Image.new("RGB", (48, 60), "white").save(pdf)
    digest = books.checksum(pdf)
    saved = tmp_path / "book.eqbook"
    saved.write_bytes(b"fixed directory")
    content = dict(
        volumes=dict(book=dict(source=digest)),
        files={"book.eqbook": books.checksum(saved)},
    )
    books.RELEASE.write_text(json.dumps(content))
    listing = books.sources([pdf])
    assert listing[0].cache == saved and books.checked(listing) == 1
    with pytest.raises(ValueError):
        books.checked(listing * 2)
    manifest = tmp_path / "personal.json"
    manifest.write_text(
        json.dumps(
            dict(
                format="EquiSymbol/Books/1",
                release=books.checksum(books.RELEASE),
                sources=[["book", "Example", str(pdf)]],
            )
        )
    )
    manifest.chmod(0o600)
    assert books.personal(manifest) == listing
    manifest.chmod(0o644)
    with pytest.raises(PermissionError):
        books.personal(manifest)
    pdf.write_bytes(b"replacement")
    with pytest.raises(ValueError):
        books.checked(listing)
