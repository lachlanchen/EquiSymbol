"""Fresh pictures, geometry and token-array boundaries for the local sheet."""

from base64 import b64encode
from types import SimpleNamespace
import pytest
from PIL import Image
from radial.stream_folio import png
from radial.ilm.tokens import vocabulary
from equisymbol.branches import sheet, exchange


def test_sheet_file():
    page = Image.new("L", (24, 8), 255)
    page.putpixel((2, 6), 0)
    page.putpixel((19, 4), 67)
    result = exchange.transmit(
        page, SimpleNamespace(cells=[[(1, 3, 8, 8), (11, 3, 21, 8)]])
    )
    buf = sheet.pack(result, True)
    picture, screen = sheet.reopen(buf)
    assert png(picture) == png(page) and screen
    for fault in (buf[:-1], buf[4:], b"EQS1\xff\xff\xff\xff" + buf[8:], buf + b"K"):
        with pytest.raises(ValueError):
            sheet.reopen(fault)


def test_equivalent_fields():
    p = ["他不在家。", "他在哪里？", "在家", "不在家"]
    m = dict(kind="fields", fields=p, face="square")
    original, layout = sheet.surface(m)
    converted, other = sheet.surface(
        dict(m, fields=[vocabulary().encode(q) for q in p])
    )
    img, adapt = sheet.surface(
        dict(kind="image", data=b64encode(png(original)).decode())
    )
    assert not layout and not other and not adapt
    assert png(img) == png(converted) == png(original)
    for error in ([True], False, [123456789], [], None, {"key": "abc"}):
        with pytest.raises(ValueError):
            sheet.read(error)
    for payload in (
        dict(m, face="typo"),
        dict(m, fields=p[:3]),
        dict(kind="path", value="page.png"),
    ):
        with pytest.raises(ValueError):
            sheet.surface(payload)
