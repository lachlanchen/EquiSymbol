from types import SimpleNamespace
from dataclasses import replace
from PIL import Image
import pytest

from radial.stream_folio import Glyph, Folio
from radial.stream_page_reading import resolve
from radial.read_lines import Reader
from radial.stream_ink_sheet import unpack


@pytest.fixture(scope="module")
def example():
    reader = Reader.load()
    mark = Glyph.from_image(
        Image.new("RGB", (31, 29), "#634015"),
        method="ink",
        confidence=0.61,
        suggested="𠮷",
        box=(0, 0, 31, 29),
    )
    other = Glyph.from_image(
        Image.new("RGBA", (21, 19), (200, 45, 71, 32)), method="region", box=(1, 34, 22, 53), line=1
    )
    space = replace(reader.joint.alphabet.spelling.cell("\n"), text="\n", method="layout", line=1)
    return reader, Folio((mark, space, other))


def test_keep_the_image_of_an_unknown(example):
    engine, page = example
    res = resolve(engine.layout, page, "join")
    assert res.letters == ("𠮷", None)
    assert res.record()["image_only"] == [2]
    assert res.quote(0, 2).cells == page.cells
    assert res.surface(engine.joint).cells[-1].rgba == page.cells[2].rgba
    all_pixels = resolve(engine.layout, page, "space", confidence=0.9)
    assert all_pixels.letters == (None, " ", None) and all_pixels.record()["image_only"] == [0, 2]
    flow = all_pixels.surface(engine.joint)
    assert flow.cells[0].rgba == page.cells[0].rgba and flow.cells[-1].rgba == page.cells[-1].rgba
    scan = SimpleNamespace(
        folio=page,
        view=SimpleNamespace(orientation=SimpleNamespace(turns=0), deskew=0.0),
        plane=Image.new("L", (31, 53)),
    )
    files, detail = engine.archive(scan, all_pixels)
    assert unpack(files["original.html"]).fingerprint == page.fingerprint
    assert unpack(files["reading.html"]).fingerprint == flow.fingerprint
    assert detail["positions"] == [0, 1, 2] and detail["omitted"] == []
    assert detail["original"] == page.fingerprint


def test_change_at_a_cut(example):
    engine, page = example
    assert resolve(engine.layout, page, "join", replace={0: "林"}).letters == ("林", None)
    with pytest.raises(ValueError):
        resolve(engine.layout, page, "learned", replace={1: "林"})
    with pytest.raises(ValueError):
        resolve(engine.layout, page, "learned", replace={3: "林"})
    with pytest.raises(ValueError):
        resolve(engine.layout, page, "join", confidence=float("nan"))
    with pytest.raises(ValueError):
        resolve(engine.layout, page, "join", replace={0: "森林"})
