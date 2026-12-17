from io import BytesIO
from zipfile import ZipFile
from PIL import Image
import pytest

from . import pictures


class Face:
    def print(self, p):
        sheet = Image.new("L", (8 * len(p), 32), 255)
        for i, code in enumerate(p):
            sheet.paste((ord(code) % 2) * 190, (i * 8, 4, i * 8 + 6, 27))
        return sheet, list(p)


def test_capture_once_and_blind():
    r = dict(id="a", passage="xy", question="?", language="en", group="g")
    rows = [r, dict(r, id="b", question="second"), dict(r, id="c", passage="yz")]
    with ZipFile(BytesIO(), "w") as z:
        records, census = pictures.capture(rows, {"en": Face()}, z)
        assert census == dict(pages=2, by_language={"en": 2}, files=4, shared=0, rows=3)
        a, b, c = records
        assert a["page"] == b["page"] != c["page"]
        for p in (a, c):
            for view, k in p["page"]["views"].items():
                raw = z.read(k)
                assert pictures.rawsha(raw) == k
                with Image.open(BytesIO(raw)) as im:
                    assert im.format == dict(clean="PNG", jpeg="JPEG")[view]
        with pytest.raises(ValueError):
            pictures.capture([dict(r, absent=True)], {"en": Face()}, z)


def test_identical_pixels_keep_distinct_recipients():
    r = dict(id="a", passage="xy", question="?", language="en", group="g")
    rows = [r, dict(r, id="b", passage="zw")]
    with ZipFile(BytesIO(), "w") as z:
        records, census = pictures.capture(rows, {"en": Face()}, z)
        assert census["shared"] == 2 and len(z.namelist()) == 2
        a, b = records
        assert a["page"]["views"] == b["page"]["views"]
        assert a["page"]["passage"] != b["page"]["passage"] and a["id"] != b["id"]
