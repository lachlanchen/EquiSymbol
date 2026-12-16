"""Conditional optical state, including later questions and actual image cuts."""

from itertools import product
from types import SimpleNamespace
import os
from io import BytesIO

import numpy as np
import torch
from PIL import Image, ImageDraw
import pytest

from equisymbol.alphabet_attention import sequential, AlphabetReader, Pictured
from equisymbol.open_page import _look, _measure, _look_cuda, _measure_cuda, open_page
from equisymbol.visual_features import Space, Camera, FeatureReader
from equisymbol.context_reader import ContextReader
from radial.stream_folio import Folio, Glyph


def test_exhaustive():
    # The first two rows are independent measurements, the third is a gap.
    for z in product([-1, 0, 1], repeat=5):
        values = torch.tensor(z, dtype=torch.float32)[:, None]
        x = torch.tensor([[-1.0], [1.0], [2.0]])
        v = torch.eye(5)
        s = torch.tensor(2.0)
        gaps = torch.tensor([False, False, True])
        args = (x, values, v, s, torch.arange(5), gaps)
        h, state = _measure(*args, 0.5, block=2)
        p = (x @ values.T * s).softmax(1)
        p[2] = v[0]
        torch.testing.assert_close(state.mean, p)
        assert h[0].long().tolist() == p.argmax(1).tolist()
        for q in (torch.tensor([1, 3, 1]), torch.tensor([4, 0, 0, 2])):
            keep = q != 2
            out, _, mean = sequential(*args, q, keep, 0.5, block=2)
            y = _look(state, values, s, q, keep)
            torch.testing.assert_close(p[:, q] * keep, y.T)
            assert torch.equal(y, out[3:]) and torch.equal(h, out[:3]) and torch.equal(mean, state.mean)


@pytest.mark.skipif(
    os.getenv("TRITON_INTERPRET") != "1" and not torch.cuda.is_available(),
    reason="CUDA or CPU interpreter",
)
def test_gpu_layout():
    from equisymbol.alphabet_tiles import contract

    device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
    rng = torch.Generator().manual_seed(79)

    def rows(n, w):
        y = torch.randn(n, w, generator=rng)
        return torch.nn.functional.normalize(y, dim=-1).half().to(device)

    x, k, v = rows(33, 256), rows(257, 256), rows(257, 128)
    # Tie across reduction groups and a new query straddling the last tile.
    k[0] = k[-1] = x[0]
    s = torch.tensor(32.0, device=device)
    gaps = torch.arange(len(x), device=device) == 2
    args = (x, k, v, s, torch.arange(257, device=device), gaps)
    h, z = _measure_cuda(*args, 0.5)
    for n in [3, 65]:
        ids = torch.arange(n, device=device)
        ids[2] = 256
        keep = ids != 1
        y = _look_cuda(z, k, s, ids, keep)
        out, _, mean = contract(*args, ids, keep, 0.5)
        assert torch.equal(h, out[:3]) and torch.equal(y, out[3:]) and torch.equal(mean, z.mean)
        assert h[0, 0] == 0 and y[0, 2] == 1 and y[1].sum() == 0


def make_image():
    pic = Image.new("L", (313, 97), 255)
    pen = ImageDraw.Draw(pic)
    for y in (6, 52):
        for x in range(20, 290, 27):
            pen.rectangle((x, y, x + 17, y + 26), outline=0, width=3)
    data = BytesIO()
    pic.save(data, format="PNG")
    return data.getvalue()


@pytest.fixture()
def reader():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(131)
        net = ContextReader().eval().requires_grad_(False)
        eye = Camera().eval().requires_grad_(False)
        with torch.no_grad():
            eye.locate[-1].bias[0] = 1
        register = tuple(Glyph.from_image(Image.new("RGBA", (8, 8), (i, 42, 0, 255))) for i in range(27))
        space = Space(
            register,
            torch.randn(27, 384),
            torch.nn.functional.normalize(torch.randn(27, 256), dim=-1),
            torch.arange(27),
            torch.arange(27),
        )
        m = SimpleNamespace(
            layer=SimpleNamespace(eye=FeatureReader(eye, space, "fixture")),
            context=SimpleNamespace(layer=net, device=torch.device("cpu")),
            prepare=lambda cells: Pictured(cells),
        )
        return AlphabetReader(m)


def test_answer_and_reask(reader, monkeypatch):
    raw = make_image()
    a, b = reader.register[1:3]
    q1, q2 = Folio((a, b, a)), Folio((b, a, b, b))
    expected = [reader.read(q, raw) for q in (q1, q2)]
    page = open_page(reader, raw)
    assert len(page.stream()) == len(page.stream(proposed=True)) == len(page)
    assert page.storage()["features"] == (256 * 4 + 2 * 4 + 1 + 128 * 4) * len(page)
    monkeypatch.setattr(reader, "_centers", lambda *args: pytest.fail("Unexpected second scan"))
    for i in (1, 0, 0, 1):
        result = page.ask((q1, q2)[i])
        earlier = expected[i]
        assert result.boxes == earlier.boxes
        assert result.evidence == earlier.evidence and result.visual == earlier.visual
        assert result.probability == earlier.probability
        assert page.stream(result.left, result.right) == result.evidence
    assert not np.any(page.observe(q2).positions(erase=True)[1][:, 8:])
    with pytest.raises(ValueError):
        page.ask(Folio(()))
    with pytest.raises(ValueError):
        page.ask(Folio((b,) * 959))


def test_empty_image(reader):
    with pytest.raises(ValueError):
        open_page(reader, Image.new("L", (441, 39), 255))


def test_unregistered_picture_reenters_without_a_name(reader):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(39)
        reader.reader.eye = (
            torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(48 * 48, 128))
            .requires_grad_(False)
            .eval()
        )
    raw = make_image()
    page = open_page(reader, raw)
    # No glyph of the scanned image is in this 27-picture synthetic palette.
    mark = page.stream(0, 1).cells[0]
    query = Folio((mark, reader.register[2], mark))
    with torch.inference_mode():
        baseline = reader.observe(query, raw, controls=False)
        retained = page.observe(query)
        assert torch.equal(baseline.head, retained.head)
        assert np.array_equal(baseline.expected, retained.expected)
        assert np.count_nonzero(retained.expected[[0, 2], 8:]) == 0
    assert page.ask(query).visual == reader.read(query, raw).visual
