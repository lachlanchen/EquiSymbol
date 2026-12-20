from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image
from radial.stream_folio import Folio, Glyph
from equisymbol.visual_dialogue import (
    ink,
    intake,
    mixed,
    print_page,
    prompt,
    reading,
    sheet,
)


def raw(w=37, h=68, frames=1):
    f = BytesIO()
    im = Image.new("RGBA", (w, h), (90, 120, 210, 90))
    if frames == 2:
        im.save(
            f,
            format="PNG",
            save_all=True,
            append_images=[Image.new("RGBA", (w, h), "red")],
        )
    else:
        im.save(f, format="PNG")
    return f.getvalue()


def test_normal_picture_canonical_without_a_processor():
    blob = raw()
    assert intake.splice(None, "語", blob, "?") == mixed.splice("語", blob, "?")
    assert intake.splice(None, "Hello", "世界").spelling() == "Hello世界"


def test_read_and_reopen_in_place(monkeypatch):
    blob = raw()
    before = ink.photo(blob)
    keeper = Glyph.from_image(before)
    q = reading.take(Folio((keeper,)))
    records = []

    def capture(proc, data, n):
        assert proc == 17 and data == blob
        records.append(n)
        return keeper

    monkeypatch.setattr(sheet, "RAW_INLINE", 1)
    monkeypatch.setattr(sheet, "inline", capture)
    line = intake.splice(17, q, " and ", blob, reading.take("X"), blob)
    assert records == [3, 3] and line == mixed.splice(keeper, " and ", blob, "X", blob)
    assert line == reading.take(line.glyphs)


def test_large_page_allocates_role_budget_and_preserves_alpha(monkeypatch):
    blob = raw()
    original = ink.photo(blob)
    seen = []
    model = SimpleNamespace(detector=None, proc="proc")

    def fake(proc, image, limit):
        assert proc == "proc"
        assert image.tobytes() == original.tobytes()
        seen.append(limit)
        return image.resize((5, 9))

    monkeypatch.setattr(sheet, "compact", fake)
    monkeypatch.setattr(ink, "MAX_PIXELS", 2000)
    monkeypatch.setattr(
        print_page, "take", lambda value, detector, camera: ink.photo(value).size
    )
    for page in [True, False]:
        assert intake.take(blob, model, None, page=page) == (5, 9)
    assert seen == [prompt.PAGE, prompt.ASK]


def test_no_animation_or_outsize(monkeypatch):
    monkeypatch.setattr(sheet, "MAX_SHEET", 4096)
    for blob in (b"x", raw(65, 64), raw(9, 9, 2), b""):
        with pytest.raises(ValueError):
            intake.splice(None, "read", blob)
        with pytest.raises(ValueError):
            intake.take(blob, None, None)
