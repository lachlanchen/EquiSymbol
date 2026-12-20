from io import BytesIO
from PIL import Image, ImageChops
import pytest
from equisymbol import open_inscription as app
from equisymbol.visual_dialogue import open_forms as forms, ink


def test_recover_water_and_fire_without_reading():
    book = forms.Atlas()
    prompt = "先给我看@的金文，再给我篆书，最后附上拼音。"
    raw = [app.prepare(prompt, atlas=x, book=book) for x in "水火"]
    for data in raw:
        im = Image.open(BytesIO(data))
        assert not im.info
        assert im.width < 1024 and im.height < 384
    a, b = map(ink.photo, raw)
    assert a.size == b.size
    left, t, r, u = ImageChops.difference(a, b).getbbox()
    assert 0 < r - left <= 25 and 0 < u - t <= 25
    assert raw[0] == app.prepare(
        prompt,
        picture=book.picture(
            next(q for q in book.lookup("水").pictures if q["stage"] == "oracle")
        ),
    )


def test_no_name_or_collision_repair():
    book = forms.Atlas()
    for q in ["", "写", "@@"]:
        with pytest.raises(ValueError):
            app.prepare(q, atlas="水", book=book)
    with pytest.raises(ValueError):
        app.prepare("@", atlas="no entry", book=book)
    with pytest.raises(ValueError):
        app.insert("@", Image.new("RGBA", (96, 88), (2, 5, 4, 0)))
    shape = app.insert("X@Y", Image.new("L", (48, 81), 0)).cells[1]
    assert shape.anonymous() == shape and shape.text is None
