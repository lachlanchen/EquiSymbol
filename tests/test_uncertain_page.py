"""Full-size frozen shapes, isolated from all official question and answer files."""

from io import BytesIO
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch
from equisymbol.visual_features import Camera, Space, FeatureReader
from equisymbol.context_reader import ContextReader
from equisymbol.uncertain_page import Reader, image, prepare
from equisymbol.visual_moments import logits, Bands
from equisymbol.visual_runs import expected
from equisymbol.lines import measure
from radial.stream_folio import Glyph, Folio
from radial.stream_attention_transfer import positions
from radial.stream_visual_quotation import Page, blank_question
from radial.ilm.paper import photo


@pytest.fixture(scope="module")
def net():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(692)
        return ContextReader().eval().requires_grad_(False)


def example():
    im = Image.new("L", (311, 91), 255)
    painter = ImageDraw.Draw(im)
    for y in (6, 50):
        for x in range(15, 291, 28):
            painter.rectangle((x, y, x + 18, y + 25), outline=0, width=3)
    return im


def test_bands():
    m = Camera().eval().requires_grad_(False)
    b = Bands(m, "cpu")
    assert b.bytes > 0
    sample = np.random.default_rng(9).integers(0, 256, (7, 32, 880), dtype=np.uint8)
    a = m(torch.from_numpy(sample).float() / 255.0)
    c = b(sample)
    for x, y in zip(a, c, strict=True):
        torch.testing.assert_close(x, y, rtol=1e-4, atol=5e-7)


@pytest.mark.parametrize("mode", ["PNG", "JPEG", "RGBA"])
def test_geometry(mode):
    f = BytesIO()
    im = example()
    if mode == "RGBA":
        im = im.convert("RGBA")
    im.save(f, format="PNG" if mode == "RGBA" else mode)
    raw = f.getvalue()
    v = image(raw)
    assert v.convert("RGBA").tobytes() == photo(raw).tobytes()
    a, b = prepare(v)
    x, y = measure(photo(raw))
    assert np.array_equal(a, x)
    assert len(b) == len(y) == 2
    for c, d in zip(b, y, strict=True):
        assert c.box == d.box and c.scale == d.scale
        assert c.picture.tobytes() == d.picture.tobytes()


@torch.inference_mode()
def test_exact_reading(net):
    rng = np.random.default_rng(298)
    for m, n, pad in ((2, 6, 13), (31, 97, 192), (19, 230, 384), (102, 858, 960)):
        for erase in (True, False):
            index = rng.integers(1, 51, m + n, dtype="i4")
            keys = torch.zeros((1, pad), dtype=torch.int32)
            keys[0, : len(index)] = torch.from_numpy(index)
            base = torch.zeros(1, pad, 18, dtype=torch.uint8)
            base[0, : len(index)] = torch.from_numpy(positions(index, m))
            sizes = torch.tensor([[m, n]])
            page = Page(keys, base, None, sizes)
            if erase:
                page = blank_question(page)
            bank = torch.randn(51, 384)
            bank[0] = 0
            truth = net(page, bank)
            soft = expected(index[:m], index[:m, None] == index[m:][None])
            physical = net.encoder.optical(bank)[page.source.long()]
            if erase:
                soft[:, 8:] = 0
            z = torch.zeros((1, pad, 18))
            z[0, : m + n] = torch.from_numpy(soft)
            candidate = logits(net, physical, z, sizes)
            torch.testing.assert_close(candidate, truth, rtol=5e-5, atol=4e-5)
            assert candidate.argmax() == truth.argmax()


@pytest.fixture()
def system(net):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(131)
        state = Camera().requires_grad_(False).eval()
        with torch.no_grad():
            state.locate[-1].bias[0] = 1
        photos = tuple(Glyph.from_image(Image.new("RGBA", (8, 7), (j, 8, 0, 255))) for j in range(23))
        batch = torch.randn(23, 384)
        book = Space(
            photos,
            batch,
            torch.nn.functional.normalize(torch.randn(23, 256), dim=-1),
            torch.arange(23),
            torch.arange(23),
        )
        q = Folio((photos[1], photos[2], photos[1]))
        camera = FeatureReader(state, book, "testing")
        model = SimpleNamespace(
            context=SimpleNamespace(layer=net, device=torch.device("cpu")),
            layer=SimpleNamespace(eye=camera),
            prepare=lambda arg: SimpleNamespace(working=SimpleNamespace(visual=q)),
        )
        return Reader(model)


@torch.inference_mode()
def test_complete_image(system):
    a = system.observe(None, example())
    assert len(a.question) == 3 and len(a.field) > 0
    assert a.point.shape == a.mean.shape == (len(a.field), 128)
    assert a.hard.shape == a.expected.shape == (len(a.field) + 3, 18)
    assert np.allclose(a.expected[:, :8], a.hard[:, :8])
    assert not np.any(a.positions("runs", erase=True)[1][:, 8:])
    assert a.field.stream().cells == tuple(
        Glyph.from_image(a.field.original.crop(box)) for box in a.field.boxes.tolist()
    )
    for mode in ("point", "mean", "runs"):
        r = a.answer(system.attention, mode)
        assert r.evidence.cells == a.field.stream().cells[r.left : r.right]
        assert r.visual.cells == a.field.stream(proposed=True).cells[r.left : r.right]
        assert len(r.boxes) == len(r.evidence)
        again = system.read("ignored", example(), mode=mode)
        assert again.evidence == r.evidence and again.visual == r.visual
    with pytest.raises(ValueError):
        system.read("ignored", Image.new("L", (70, 44), 255))
    with pytest.raises(ValueError):
        system.observe("ignored", example(), controls=False).positions("point")
    with pytest.raises(ValueError):
        a.field.stream(-1)
