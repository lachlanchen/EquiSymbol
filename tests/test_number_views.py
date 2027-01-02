"""Examples use no benchmark material and no model weights."""

from io import BytesIO
import pytest
from PIL import Image
from research.written_numbers import panel as p, sources
from equisymbol.written_numbers import forms


def test_primary_and_fallback_are_fonts():
    faces = p.fonts()
    en = faces["en"]
    assert "₺" not in en.known and "₺" in en.covered
    runs = list(en.runs("12₺ each"))
    assert [t for _, t in runs] == ["12", "₺", " each"]
    assert [f for f, _ in runs] == [en.regular, en.extra, en.regular]
    for code, q in [
        ("en", "A notebook costs ₺12. How much for five notebooks?"),
        ("zh", "桌上有十二支铅笔，还要买多少支才够三十支？"),
    ]:
        face = faces[code]
        rendered, count = p.picture(q, face, code)
        with Image.open(BytesIO(rendered)) as v:
            assert v.getextrema() == (0, 255) and v.mode == "L" and not v.info
            assert v.size == (1064, 46 * count + 24)
    with pytest.raises(ValueError):
        p.picture("a \U0010ffff", en, "en")


def test_breaks():
    face = p.fonts()["en"]
    q = "Do not break a numeral across two lines. " * 5
    lines = list(p.wrap(q.strip(), face, True))
    assert len(lines) > 1 and " ".join(lines) == q.strip()
    assert all(face.width(t) <= p.WIDTH for t in lines)


def test_surface():
    assert sources.identifier("É: ５０,000.00") == sources.identifier(
        "E\u0301 50000.00"
    )
    assert sources.identifier("a12") != sources.identifier("a21")
    assert sources.number("item\n#### -1,009.50") == "-1009.50"
    for value in ("2", "#### 2 each", "#### 3.6.7"):
        with pytest.raises(ValueError):
            sources.number(value)
    assert forms.tidy(" x\t \n a\u0300 ") == "x à"
    assert set(forms.REQUEST) == {"number", "work"}
