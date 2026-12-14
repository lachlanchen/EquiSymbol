from io import BytesIO
import pytest
from PIL import Image
import torch

from radial import read_strokes as reader
from radial.stream_folio import Folio, Glyph, png


@pytest.mark.parametrize("variant", ["field", "dense"])
def test_body_only_observations_ignore_label(variant):
    torch.manual_seed(42)
    net = reader.Ink(variant, 16).eval().requires_grad_(False)
    model = reader.Reader(net, "abcdefghijklmnop")
    im = Image.new("L", (32, 32), 255)
    blank = Glyph.from_image(im)
    im.paste(0, (12, 2, 17, 29))
    a = Glyph.from_image(im, text="甲")
    b = Glyph.from_image(im, text="b")
    stream = Folio((a, b, blank))
    top = model.read(stream, threshold=0)
    assert top[0] == top[1] and len(top[0]["candidates"]) == 5
    assert top[2]["reading"] is None and not top[2]["visible"]
    assert not top[2]["candidates"]
    expected = net(reader.images(torch.from_numpy(reader.optical(stream.cells))))[0]
    actual = model.logits(torch.from_numpy(reader.optical(stream.cells)))[0]
    torch.testing.assert_close(actual, expected, atol=5e-5, rtol=1e-5)
    with pytest.raises(ValueError):
        model.read(stream, threshold=float("nan"))


def test_single_retains_rgb_and_alpha():
    im = Image.new("RGBA", (17, 23), (23, 22, 2, 12))
    assert reader.single(png(im)).cells[0].rgba == im.tobytes()
    raw = BytesIO()
    im.save(raw, format="PNG", save_all=True, append_images=[Image.new("RGBA", im.size, "blue")])
    with pytest.raises(ValueError):
        reader.single(raw.getvalue())


def test_refuse_foreign_weights():
    with pytest.raises(ValueError):
        reader.Reader.load("reading")
