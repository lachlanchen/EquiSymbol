from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import numpy as np
from PIL import Image
import pytest
from radial.stream_folio import Folio, Glyph
from radial.stream_shaping import Shaper, UnavailableOutline
from radial.stream_ink_sheet import unpack
from radial.shape_glyphs import export


@pytest.fixture(scope="module")
def shaper():
    return Shaper()


@pytest.mark.parametrize("plain,expanded", [("Å", "A\u030a"), ("cầu", "câ\u0300u")])
def test_identical_drawing_distinct_source(shaper, plain, expanded):
    a, b = shaper(plain), shaper(expanded)
    assert a.cells == b.cells
    assert a.fingerprint == b.fingerprint and a.correspondence != b.correspondence
    assert a.recover(0, b.cells) == plain and b.recover(0, a.cells) == expanded
    assert a.locate(0, len(plain)) == b.locate(0, len(expanded))
    assert b.locate(0, expanded.index("\u030a" if len(expanded) == 2 else "\u0300")) is None


def test_ink_has_priority_over_a_reading(shaper):
    a = shaper("office")
    # Standard Noto Serif draws ffi as a single ligature.
    assert a.locate(1, 4) == (1, 2)
    assert a.locate(1, 3) is None and a.locate(2, 4) is None
    assert a.recover(1, a.cells.take([1])) == "ffi"
    assert a.locate(-1, 1) is None and a.locate(2, False) is None
    with pytest.raises(ValueError):
        a.recover(1, shaper("f").cells)
    with pytest.raises(ValueError):
        replace(a, text="offIce")
    with pytest.raises(ValueError):
        replace(a, offsets=(0, 1, 2, 5, 6))
    labelled = Folio((replace(a.cells.cells[0], suggested="o"),) + a.cells.cells[1:])
    with pytest.raises(ValueError):
        replace(a, cells=labelled)


def test_right_to_left_context(shaper):
    source = shaper("عرب")
    assert source.rtl_cells == 3
    assert shaper("ع").cells.cells[0] != source.cells.cells[0]
    for i, c in enumerate("عرب"):
        assert source.recover(i, source.cells.take([i])) == c
    mixed = shaper("ABC عرب 12 ع")
    assert mixed.rtl_cells >= 4 and mixed.cells.cells[-1] == shaper("ع").cells.cells[0]


@pytest.mark.parametrize(
    "text",
    ["गाँव में खेती", "क्‍ष", "Å office", "山 River 1", "نَجْمُ النَّهارِ", "a\r\nb\tc", "a\u00adb", "\u200fعالم"],
)
def test_cut_boundary_and_line_replay(shaper, text):
    shaped, (line, cells) = shaper.compare(text)
    assert shaped.recover(0, shaped.cells) == text and shaped.cells == shaper(text).cells
    assert len(shaped.cells) <= shaped.graphemes <= len(text)
    assert shaped.cells == shaped.cells.strip_labels()
    assert np.sum(abs(line.astype(np.int32) - cells)) / line.sum() < 0.01
    assert (line > 0).any() and np.all(line[[0, -1]] == 0)
    for i, (start, end) in enumerate(zip(shaped.offsets, shaped.offsets[1:])):
        assert shaped.locate(start, end) == (i, i + 1)
        assert shaped.recover(i, shaped.cells.take([i])) == text[start:end]


def test_reject_empty_or_missing(shaper):
    for t in (None, "", "\x00", "\ud800"):
        with pytest.raises(ValueError):
            shaper(t)
    for t in ("\U0010ffff", "\u00ad"):
        with pytest.raises(UnavailableOutline):
            shaper(t)
    assert shaper(" ").cells.cells[0].rgba == b"\xff" * (33 * 33 * 4)


def test_editable_physical_export(shaper):
    x = shaper("中文 office Å العربية हिन्दी")
    files = export(x, pictures_only=True)
    assert set(files) == {"page.html", "page-000.png"}
    assert not Image.open(BytesIO(files["page-000.png"])).info
    assert Folio.join([files["page-000.png"]]) == unpack(files["page.html"]) == x.cells
    pic = x.cells.cells[0].original()
    pic.putpixel((2, 3), (0, 10, 20, 255))
    other = Glyph.from_image(pic)
    edited = Folio((other,) + x.cells.cells[1:])
    assert Folio.join(edited.pages()) == edited
    with pytest.raises(ValueError):
        x.recover(0, edited)
    assert x.recover(1, edited.take([1])) == "文"


def test_shared_shaping_deterministic(shaper):
    samples = ("office", "हिन्दी", "Cầu", "李", "المدرسة", "123\nабв")
    with ThreadPoolExecutor(max_workers=3) as ex:
        actual = list(ex.map(shaper, samples * 2))
    assert actual == [Shaper()(t) for t in samples * 2]
