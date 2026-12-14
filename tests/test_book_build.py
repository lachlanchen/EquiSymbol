from html.parser import HTMLParser
from hashlib import sha256
import json
from pathlib import Path

import pytest

from radial import build_book, pack_book


class Surface(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            assert a["id"] not in self.ids
            self.ids.add(a["id"])
        if tag == "use":
            self.links.append(a["href"][1:])
        if tag == "script":
            assert "src" not in a


def test_controls_and_weight_packaging(monkeypatch):
    raw = Path("docs/reader.html").read_bytes()
    pack = pack_book.unique(raw.decode(), '<script type="application/json" id="pack">')
    json.loads(pack)
    monkeypatch.setattr(
        build_book,
        "assets",
        lambda _: (dict(modelFile=build_book.READER, modelJson=sha256(pack.encode()).hexdigest()), pack),
    )
    book = build_book.build()
    assert "connect-src 'self'" in book.decode()
    pin = sha256(book).hexdigest()
    both = pack_book.combine(book, raw, pin)
    assert both == build_book.build(offline=True)
    assert "connect-src 'none'" in both.decode().split("</head>")[0]
    collector = Surface()
    collector.feed(both.decode())
    assert set(collector.links) <= collector.ids
    assert {
        "inspectWord",
        "pKind",
        "qKind",
        "record",
        "run",
        "pad",
        "tiles",
        "portable",
        "lang",
    } <= collector.ids
    assert pack.encode() not in book and both.count(pack.encode()) == 1
    with pytest.raises(ValueError):
        pack_book.combine(book + b" ", raw, pin)
    with pytest.raises(ValueError):
        pack_book.combine(book, raw[:-1], pin)


def test_published_portable_bytes():
    if pack_book.PIN is None:
        pytest.skip("No release yet")
    web = Path("docs/book.html").read_bytes()
    raw = Path("docs/reader.html").read_bytes()
    doc = pack_book.combine(web, raw, pack_book.PIN)
    receipt = Path("evidence/stream-v1/page-encoder/scroll/book/browser.json")
    assert sha256(doc).hexdigest() == json.loads(receipt.read_bytes())["sha256"]
