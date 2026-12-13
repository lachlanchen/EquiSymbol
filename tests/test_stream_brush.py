from hashlib import sha256
import json

from PIL import Image, ImageDraw
import pytest
import torch
from safetensors.torch import save_file
from radial.stream_brush import Brush, Grid, Reader, GROUP, FORMAT, decode
from radial.stream_folio import Folio
from research.stream_brush_data import clean


def pictures():
    x = Image.new("RGBA", (47, 51), (255, 0, 119, 0))
    d = ImageDraw.Draw(x)
    d.line((2, 3, 26, 48), fill=(5, 4, 3, 201), width=5)
    d.line((6, 42, 41, 7), fill="black", width=4)
    return x


@pytest.mark.parametrize("width", [32, 64, 128])
def test_export_and_affinity(width):
    torch.manual_seed(1234)
    model = Brush(257).eval()
    x = torch.rand(3, 1, 48, 48)
    with torch.inference_mode():
        m = model.compact(width)
        z, v = model.features(x)
        h, w = m.features(x)
        assert torch.allclose(z[:, :width], h, atol=1e-6)
        assert torch.equal(v, w)
        g = Grid(m)
        d, p = g.scores(h)
        assert torch.allclose(model.logits(z, width).double(), d, atol=1e-5)
        assert p.shape == (3, 1024)
        assert torch.allclose(p @ g.code(256), d[:, 256])
        assert torch.allclose(g.code(22) @ g.code(113), torch.tensor(0.0, dtype=torch.float64))
        assert len(m.names.T) == width


def test_uncoded_image_and_blank_frame():
    im = pictures()
    reader = Reader(Brush(4, 32).eval(), "abcd", None)
    for obs in reader.batch([im, Image.new("L", (16, 16), 255), Image.new("RGBA", (1, 3))]):
        assert obs.text is None and obs.glyph.text is None
        assert len(obs.ink) == 1 and obs.ink.project() == "\ufffc"
        assert Folio.read(obs.ink.framed()).cells[0].rgba == obs.glyph.rgba
    obs = reader.read(im, field=True)
    assert obs.field is not None and len(obs.guesses) == 4
    assert obs.glyph.rgba == im.tobytes()


def test_edits_are_causal():
    net = Brush(4, 32).eval()
    with torch.no_grad():
        net.style.weight.zero_()
        net.style.bias.zero_()
        net.style.bias[1] = 20
    r = Reader(net, "書𓂀Ωx", 0.0)
    im = pictures()
    a = r.read(im)
    j = (r.letters.index(a.text) + 1) % 4
    b = r.read(im, edit=lambda v: v + 90 * r.grid.code(j))
    assert b.text == r.letters[j] != a.text
    assert b.glyph == a.glyph
    with pytest.raises(ValueError):
        r.read(im, edit=lambda v: v[:, 0])
    with pytest.raises(ValueError):
        r.read(im, edit=lambda v: v * float("inf"))
    with pytest.raises(ValueError):
        r.grid.code(False)
    with torch.no_grad():
        net.style.bias[GROUP] = 40
    assert r.read(im).text is None


def test_equal_expanded_code_and_bounded_transport():
    import numpy as np

    r = Reader(Brush(128, 32).eval(), [chr(1000 + i) for i in range(128)], 0.9)
    wire = r.grid.carrier
    values = decode(r.letters, wire, [7, 21])
    assert values == list(r.letters[7:8] + r.letters[21:22])
    a = wire.expanded(7)
    assert (a != wire.expanded(16)).sum() == len(a) // 2
    assert np.all(a[::2] == 1 - a[1::2])
    assert np.allclose(1 - 2 * a[::2].astype(float), r.grid.code(7) * wire.side)
    good = bytearray(wire.pack([7]))
    good[0] ^= 7
    assert wire.recover(bytes(good)).ids == (7,)
    good[0] ^= 8
    with pytest.raises(ValueError):
        wire.recover(bytes(good))


def test_clean_keeps_development_separate():
    observations = list(
        clean(
            {1: "a", 2: None},
            {1: "a", 3: None, 4: "c"},
            [(True, 1, 7), (False, 2, 8), (True, 3, 9), (True, 4, 14), (True, 4, 16)],
        )
    )
    assert [v[-1] for v in observations] == ["cross", "conflict", "conflict", None, "repeat"]


def test_card_identity(tmp_path):
    net = Brush(2, 64)
    save_file(net.state_dict(), tmp_path / "encoder.safetensors")
    (tmp_path / "names.json").write_text('["A","B"]')
    files = {p.name: sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()}
    receipt = tmp_path / "model.json"
    receipt.write_text(json.dumps(dict(format=FORMAT, width=64, files=files, threshold=None)))
    pin = sha256(receipt.read_bytes()).hexdigest()
    r = Reader.load(receipt, pin)
    assert r.model.width == 64
    (tmp_path / "names.json").write_text('["B","A"]')
    with pytest.raises(ValueError):
        Reader.load(receipt, pin)
