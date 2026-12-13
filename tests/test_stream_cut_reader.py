from dataclasses import replace
from types import SimpleNamespace

import pytest
from PIL import Image

from radial.stream_cut_reader import from_estimates, restore
from radial.read_lines import Reader
from radial.stream_folio import Glyph, Folio


@pytest.fixture(scope="module")
def sample():
    cam = Reader.load()
    mark = Glyph.from_image(
        Image.new("RGB", (20, 26), "black"),
        method="ink",
        confidence=0.3,
        box=(0, 0, 20, 26),
        suggested="G",
    )
    other = replace(mark, box=(20, 30, 40, 56), line=1, suggested="Y")
    separator = replace(cam.joint.alphabet.spelling.cell("\n"), text="\n", method="layout", line=1)
    page = Folio((mark, separator, other))
    estimates = SimpleNamespace(original=page, letters="abc", probability=(0.21, 0.91, 0.99))
    return cam, page, estimates


def test_original_unknown_and_known(sample):
    cam, page, estimated = sample
    res = from_estimates(cam.layout, page, estimated, 0.95)
    assert res.letters[0] is None and res.letters[-1] == "c"
    assert res.record()["image_only"] == [0]
    view = res.surface(cam.joint)
    assert view.cells[0].rgba == page.cells[0].rgba
    assert res.quote(0, len(res.letters)).cells == page.cells
    assert res.mapping.value.count("b") == 0
    with pytest.raises(ValueError):
        from_estimates(cam.layout, Folio(page.cells[1:]), estimated, 0.2)
    with pytest.raises(ValueError):
        from_estimates(cam.layout, page, estimated, float("nan"))


def test_fitted_public_layer(sample):
    cam, page, _ = sample
    layer = restore()
    assert sum(p.numel() for p in layer.layer.parameters()) == 1371076
    assert layer.label == "cuts" and len(layer.alphabet) == 34840
    out = layer.read(page)
    assert out.original is page
    assert len(out.data) == 12
    assert from_estimates(cam.layout, page, out).letters[0] == out.letters[0]
