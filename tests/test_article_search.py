import hashlib
from types import SimpleNamespace as NS

import pytest
from radial.stream_folio import Folio, Glyph, png
from equisymbol import article, paper_reader as reader, paper_search as app
from equisymbol.document_eye import page_search, desk, runtime
from ilm_article import Article, _packet, ReadingError
from PIL import Image


def stub():
    stream = article.visual.paint("Day")
    src = article.Reading(stream, stream, None)
    paper = NS(
        addresses=[reader.Address(1)],
        index=NS(sources=[src]),
        meta=dict(channel="text"),
    )
    surfaces = reader.Carrier.make(reader.lexicon(), stream)
    response = NS(
        word=None,
        left=0,
        right=3,
        probability=0.9,
        bank_mass=None,
        boxes=None,
        packets=lambda: (surfaces, surfaces),
    )
    test = NS(
        paper=paper,
        question=src,
        ranked=(NS(location=0, field=1, score=1.0),),
        method="match",
        ask=lambda j: NS(output=response),
    )
    test.summary = lambda n: reader.Search.summary(test, n)
    return test


def test_exact_wire():
    item = app.collect(stub())
    resp = desk.encode(item) | dict(continuation="d" * 64, reused=False, processing={})
    assert _packet(resp).text == "Day"
    resp["record"]["reply"]["end"] = 2
    with pytest.raises(ReadingError):
        _packet(resp)
    resp["record"]["reply"]["end"] = 3
    resp["files"]["answer.eqg"] = resp["files"]["answer.png"]
    with pytest.raises(ReadingError):
        _packet(resp)


def test_ticket_and_expiry():
    count = []

    def open_book(raw, **range_):
        count.append(raw)
        return NS(ask=lambda q, **opts: app.collect(stub(), **opts))

    station = page_search.Station(NS(open=open_book))
    client = Article()
    client.client._exchange = lambda path, obj, pdf: station.request(obj, pdf)
    reply = client.ask("Which day?", "Day")
    ticket = client.ticket
    assert (
        not reply.reused
        and _packet(
            desk.encode(app.collect(stub()))
            | dict(continuation=ticket, processing={}, reused=False)
        ).text
        == reply.text
    )
    assert client.ask("When?").reused and ticket != client.ticket and count == ["Day"]
    prompt = dict(
        room="papers", question=dict(kind="text", value="Where?"), continuation=ticket
    )
    assert station.request(prompt) == dict(error="expired")
    prompt["continuation"] = client.ticket
    for wrong in (
        dict(last=5),
        dict(page="Day"),
        dict(rank=False),
        dict(compose=True),
        dict(unused=True),
    ):
        with pytest.raises(ValueError):
            station.request(prompt | wrong)
    station.until = 1
    assert station.request(prompt) == dict(error="expired") and station.volume is None


def test_pictured_preservation():
    item = stub()
    import numpy as np

    image = Image.new("RGB", (20, 10), "white")
    extra = article.Reading(
        item.question.visual,
        image,
        np.array(
            [[0, 1, 8, 7, 1, 0], [8, 1, 12, 7, 2, 0], [12, 1, 20, 7, 3, 0]], np.int32
        ),
    )
    item.paper.addresses = [reader.Address(1, page=4, rectangle=(200, 300, 220, 310))]
    item.paper.index.sources = [extra]
    item.paper.views = {4: ((560, 770), Image.new("RGB", (280, 385), "white"))}
    base = item.ask(1)
    base.output.boxes = extra.cuts[:, :4].tolist()
    display = base.output.packets()[1]
    raw = reader.Carrier.make(
        reader.lexicon(),
        Folio(tuple(Glyph.from_image(image.crop(box)) for box in base.output.boxes)),
    )
    item.ask = lambda i: base
    with pytest.raises(ArithmeticError):
        app.collect(item)
    base.output.packets = lambda: (raw, display)
    saved = app.collect(item)
    check = _packet(
        desk.encode(saved) | dict(continuation="d" * 64, reused=False, processing={})
    )
    assert check.files["result-1.png"] == png(image)
    assert check.record["quote_on_page"]["boxes"] == [
        [200, 301, 208, 307],
        [208, 301, 212, 307],
        [212, 301, 220, 307],
    ]
    assert all(
        check.record["hashes"][k] == hashlib.sha256(v).hexdigest()
        for k, v in check.files.items()
    )
    assert len(check.files["evidence.png"]) > 0


def test_no_tag_or_path_traversal():
    packet = runtime.Envelope(
        dict(format="EquiSymbol/Article/1", method="match", hashes={"../a.png": "a"}),
        {"../a.png": b"x"},
    )
    with pytest.raises(ReadingError):
        _packet(desk.encode(packet))
    with pytest.raises(ValueError):
        app.collect(stub(), rank=True)
    with pytest.raises(ValueError):
        app.collect(stub(), rank=2)
    with pytest.raises(ValueError):
        page_search.Station(None).request(dict(room="papers", question={}))


def test_invalidated_after_failed_new_document():
    engine = NS(open=lambda *args, **k: None)
    station = page_search.Station(engine)
    station.ticket = "a" * 64
    station.volume = object()
    with pytest.raises(AttributeError):
        station.request(
            dict(
                room="papers",
                question=dict(kind="text", value="What?"),
                page=dict(kind="text", value="A"),
            )
        )
    assert station.volume is None and station.ticket is None
