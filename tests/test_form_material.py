"""Test visual addresses with a physical substitution, no model or task data."""

from io import BytesIO
from hashlib import sha256
from base64 import b64decode
import gzip
import pytest
from PIL import Image, ImageDraw
from radial import form_ink, form_material as source
from radial.build_chronicle import sealed_link


def test_word_picture_pack(tmp_path):
    sealed_link()
    pic = Image.new("L", (128, 128), 255)
    ImageDraw.Draw(pic).line([(20, 20), (35, 16), (41, 75)], fill=0, width=5)
    buf = BytesIO()
    pic.save(buf, format="PNG")
    data = buf.getvalue()
    addr = source.sha(data)
    record = dict(
        head="M",
        stage="seal",
        creator="synthetic",
        license="CC0",
        timestamp="",
        file="a.svg",
        page="https://commons.wikimedia.org/",
        sha1="",
        png=addr,
        raster=sha256(pic.tobytes()).hexdigest(),
    )
    entry = dict(head="M", aliases=["m"], slots={"seal": 0})
    ed = dict(entries=[entry], files=[record], summary=dict(heads=1, used=1, distinct=1))
    f = tmp_path / (addr + ".png")
    f.write_bytes(data)
    book = source.gallery(ed, tmp_path)
    assert book["rows"][0]["fields"] == [None, None, None, None, 0, None]
    assert b64decode(book["art"][addr]) == data
    record["license"] = "Unknown"
    with pytest.raises(ValueError, match="rights"):
        source.gallery(ed, tmp_path)
    record["license"] = "Public domain"
    f.write_bytes(data + b"1")
    with pytest.raises(ValueError, match="Unverified"):
        source.gallery(ed, tmp_path)


def test_multiple_print_routes():
    sample = source.closure([dict(head="𡃁", aliases=[])])
    assert len(set(sample)) == len(sample)
    assert all(c in sample for c in "水車云Love馬文？𡃁")
    raw = b"".join(form_ink.print_cell(c) for c in "火語I a")
    pack = source.pack(raw)
    assert gzip.decompress(b64decode(pack["data"])) == raw
    assert pack["bytes"] == len(raw)
    assert pack["sha"] == source.sha(raw)
