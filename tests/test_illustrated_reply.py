"""Boundary checks only. The live book replay uses the original two engines."""

from types import SimpleNamespace as NS

import pytest
from PIL import Image

import ilm_client as client
from equisymbol.document_eye import pictured_history as h, desk, pages, room


def mounted(monkeypatch, *, drawing=True, bad=False, scores=(0.1, 0.3, 0.3)):
    q = Image.new("RGB", (64, 32), "white")
    page = Image.new("RGB", (72, 89), "white")
    mark = pages.identity(page.convert("L"))
    address = dict(rgb=pages.identity(page))
    catalog = NS(by_id={("v", 2): {"record": {"raster": mark}}})
    columns = NS(
        details={"v": dict(id="v", name="volume", original="pdf", count=3)},
        catalog=catalog,
    )
    finder = NS(
        range=lambda name: (None, slice(7, 10), None),
        frames=NS(scores=lambda vector, span: scores if span == slice(7, 10) else []),
        encoder=NS(encode=lambda img, query: (img, None)),
    )
    eye = NS(question=lambda img: NS(key=pages.identity(img), picture=img))
    monkeypatch.setattr(
        h.inquiry,
        "Inquiry",
        lambda *args: NS(
            names={"v": "volume"}, columns=columns, finder=finder, eye=eye
        ),
    )
    art = {"history.png": b"image", "history.eqg": b"stream"}
    col = NS(
        record={
            "source": {"raster": mark},
            "sha256": {k: pages.sha(a) for k, a in art.items()},
        },
        files=art,
    )
    monkeypatch.setattr(
        h.inquiry, "evidence", lambda *args: (page, address, col if drawing else None)
    )

    def ask(question, page, mode):
        assert mode == "wide" and question.mode == page.mode == "RGB"
        picture = pages.identity(question)
        ink = pages.identity(page)
        answer = dict(
            question=picture,
            view=ink if not bad else mark,
            budget=2560,
            writer="ink",
            answer=dict(stop="eos", valid=True, text="abc"),
        )
        return NS(
            record=dict(
                mode=mode,
                written={"wide": answer},
                evidence=dict(question=dict(rgb=picture), source=dict(rgb=ink)),
            ),
            files={"wide-written.png": b"abc", "wide-written.eqg": b"x"},
        )

    return h.Illustrated(NS(eye=eye, ask=ask), columns, None), q, mark


@pytest.mark.parametrize("drawing", [True, False])
def test_one_picture_two_streams(monkeypatch, drawing):
    read, q, mark = mounted(monkeypatch, drawing=drawing)
    out = read(q, "v")
    r = out.record
    assert (r["citation"]["number"], r["citation"]["rank"]["ties"]) == (2, 2)
    assert r["citation"]["rgb"] == mark != r["citation"]["writer_rgb"]
    a = client._checked(dict(desk.encode(out), seconds=1))
    assert a.text == "abc" and a.glyphs == b"x"
    assert client._reference(a) == dict(id="v", pdf="pdf", number=2, raster=mark)
    assert ("history.eqg" in a.files) is drawing
    if drawing:
        r["illustrations"]["source"]["raster"] = "other"
        with pytest.raises(client.ReadingError):
            client._checked(dict(desk.encode(out), seconds=1))


def test_mixed_pages_rejected(monkeypatch):
    read, q, _ = mounted(monkeypatch, bad=True)
    with pytest.raises(ArithmeticError):
        read(q, "v")
    with pytest.raises(ValueError):
        read(q, "other")
    read, q, _ = mounted(monkeypatch, scores=(1, 2))
    with pytest.raises(ValueError):
        read(q, "v")


def test_require_one_book_and_no_other_page():
    wk = room.Workspace(NS(writer=None))
    wk.illustrated = lambda *a: pytest.fail("invalid source reached the camera")
    for selection, page in [
        ({}, None),
        ({"edition": "v", "book": 12}, None),
        ({"edition": "v"}, b"x"),
    ]:
        with pytest.raises(ValueError):
            wk.fresh("question", selection=selection, page=page, mode="inquiry")
