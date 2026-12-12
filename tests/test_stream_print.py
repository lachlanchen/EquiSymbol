import pytest
import numpy as np
from PIL import Image
import torch
from radial.stream_inline import Mark
from radial.stream_print import SIDE, PrintCheck, Verified, proposals, tiles, grayscale


def test_no_resize():
    source = np.arange(50 * 51, dtype=np.uint8).reshape(50, 51)
    crop = tiles(source, [(0, 0, 2, 4), (25, 23, 28, 29), (4, 2, 51, 50)])
    assert crop.shape == (3, 2, SIDE, SIDE)
    assert (crop[0, 1] == 255).sum() == 8
    assert crop[0, 0, 22, 23] == 255
    assert crop[0, 0, :22, :].sum() == 0
    assert crop[1, 0, 21, 23].item() == 255 - int(source[23, 25])
    assert int(crop[2, 1].sum()) == 47 * 48 * 255
    with pytest.raises(ValueError):
        tiles(source, [(-1, 1, 29, 48)])


class Fake:
    def candidates(self, img, floor):
        ys, xs = np.where(np.array(img) < 150)
        if not len(ys):
            return ()
        return (Mark((int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)), 0.8),)


@pytest.mark.parametrize(
    "shape,box", [((3020, 910), (330, 2025, 348, 2047)), ((991, 4351), (2191, 13, 2211, 34))]
)
def test_tiling_keeps_original_ink(shape, box):
    page = np.full(shape, 255, dtype=np.uint8)
    x, y, r, b = box
    page[y:b, x:r] = 82
    assert proposals(Fake(), page) == (Mark(box, 0.8),)
    net = PrintCheck()
    with torch.no_grad():
        net.output.weight.zero_()
        net.output.bias.zero_()
    viewer = Verified(Fake(), net, 0.65)
    image = Image.fromarray(page)
    observed = viewer.candidates(image)
    assert len(observed) == 1 and observed[0].probability == pytest.approx(2 / 3)
    out = viewer(image)
    assert len(out) == 1 and out.cells[0].rgba == image.crop(box).convert("RGBA").tobytes()
    assert not viewer.candidates(image, floor=0.8)


def test_empty_page_ignores_transparent_pixels():
    im = Image.new("RGBA", (50, 40), (66, 0, 0, 0))
    assert grayscale(im).min() == 255
    assert not Verified(Fake(), PrintCheck(), 0.01).candidates(im)
