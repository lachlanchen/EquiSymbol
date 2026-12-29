"""Seen paper is evidence. A client label alone is never a source."""

from hashlib import sha256
from types import SimpleNamespace as NS

import fitz
from PIL import Image
import pytest

import ilm_client
from equisymbol.document_eye import citation, room, pages, plate_index, history


def history_fixture(tmp_path):
    doc = tmp_path / "test.pdf"
    with fitz.open() as d:
        page = d.new_page()
        page.insert_text((32, 45), "Q")
        d.save(doc)
    with plate_index.opened(doc) as d:
        original = plate_index.picture(d, 1)
    seal = sha256(doc.read_bytes()).hexdigest()
    h = pages.identity(original)
    key = "volume1"
    desk = NS(
        details={key: dict(name="Title", count=1, original=seal)},
        sources={key: doc},
        catalog=NS(by_id={(key, 1): dict(record=dict(raster=h))}),
    )
    address = dict(id=key, number=1, pdf=seal, raster=h)
    return desk, address, original


def test_retains_exact_historical_sheet_and_checks_whole_book(tmp_path):
    desk, ref, pic = history_fixture(tmp_path)
    ws = room.Workspace(NS(writer=None), plates=desk)
    view, addr = ws._choose("question", None, dict(reference=ref))
    assert view.mode == "RGB" and pic.mode == "L"
    assert (
        pages.identity(view) == addr["rgb"]
        and ref["raster"] == addr["raster"] != addr["rgb"]
    )
    assert view.tobytes() == pic.convert("RGB").tobytes()
    assert addr["number"] == 1 and addr["book"] == "Title"
    with pytest.raises(ValueError):
        ws._choose("question", pic, dict(reference=ref))
    old = desk.sources[ref["id"]]
    old.write_bytes(old.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed"):
        ws._choose("question", None, dict(reference=ref))


def test_word_entry_checks_field_pixels_and_edition():
    img = Image.new("RGB", (90, 90), "red")
    key = "English"
    ref = dict(id=key, number=1, pdf="01" * 32, raster=pages.identity(img))
    doc = NS(
        title="Book",
        index=NS(pdf=ref["pdf"], details=[dict(rgb=ref["raster"])]),
        render=lambda i: img,
    )
    fields = NS(editions={key: doc})
    assert citation.reopen(ref, None, fields)[1]["rgb"] == ref["raster"]
    for defect in [
        dict(id="../foo"),
        dict(id=[key]),
        dict(number=0),
        dict(number=True),
        dict(number=2),
        dict(pdf=""),
        dict(raster=""),
        dict(path="unknown"),
    ]:
        with pytest.raises(ValueError):
            citation.reopen(ref | defect, None, fields)
    img.putpixel((1, 2), (0, 0, 0))
    with pytest.raises(ValueError, match="differs"):
        citation.reopen(ref, None, fields)


@pytest.mark.parametrize("mode", ["plates", "entry", "date"])
def test_saved_and_in_memory_pages_send_only_the_reference(tmp_path, mode):
    _, ref, pic = history_fixture(tmp_path)
    saved = history.png(pic)
    record = dict(mode=mode, sha256={"original.png": sha256(saved).hexdigest()})
    if mode == "plates":
        record["citation"] = dict(
            id=ref["id"], number=1, original=ref["pdf"], rgb=ref["raster"]
        )
    else:
        record.update(
            edition=ref["id"],
            citation=dict(number=1, pdf=ref["pdf"], rgb=ref["raster"]),
        )
    response = ilm_client.Reply(
        record, {"original.png": saved}, None, "ready", True, "answer", 1.0
    )
    path = response.save(tmp_path / "reply")
    client = ilm_client.Reader()
    client._turn = lambda x, p: (x, p)
    for obj in [response, path]:
        req, pdf = client.ask("More?", obj)
        assert pdf is None and req["scope"] == {"reference": ref} and "page" not in req
        with pytest.raises(ValueError):
            client.ask("More?", obj, page=1)
    (path / "original.png").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="changed"):
        client.ask("More?", path)
