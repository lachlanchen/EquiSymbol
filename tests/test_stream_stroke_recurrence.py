from hashlib import sha256

import pytest
import torch
from safetensors.torch import save_file
from radial.stream_stroke_recurrence import Strokes, from_bytes, optical_model, to_bytes
from research import reserve_stream_stroke_recurrence as data
from radial.stream_folio import Glyph, Folio
from PIL import Image


def g(n):
    return Glyph.from_image(Image.new("RGB", (4, 4), (n, 10, 20)))


def test_reservation():
    a = [(g(1), "1"), (g(2), "2"), (g(3), "1"), None, (g(4), "3")]
    items, counts = data.survey(a, {"2"})
    assert len(items) == 1 and items[0][1] == 4
    assert counts == dict(prior=1, missing=1, ambiguous=2)
    assert data.survey(a[::-1], {"2"})[0][0][0] == items[0][0]


def test_stream(tmp_path):
    f = Folio((g(4), g(8)))
    p = tmp_path / "a.zip"
    r = data.pack(f, p)
    assert data.unpack(p, r) == f
    with pytest.raises(ValueError):
        data.unpack(p, {**r, "sha": "broken"})


def test_encoder():
    torch.manual_seed(304)
    net = Strokes()
    assert sum(p.numel() for p in net.parameters()) == 8004
    assert sum(p.numel() for p in net.buffers()) == 867
    called = []
    net.local.register_forward_hook(lambda mod, args, y: called.append((id(mod), tuple(y.shape))))
    z = net(torch.rand(8, 1, 48, 48))
    assert z.shape == (8, 128)
    assert [s[2] for _, s in called] == [12, 12, 6, 6] and len(set(i for i, _ in called)) == 1
    assert torch.allclose(z.norm(dim=1), torch.ones(8))
    z[:, 2].sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
    assert net.local.weight.grad.norm() > 0
    with pytest.raises(ValueError):
        net(torch.zeros(3, 1, 48, 43))


def test_roundtrip(tmp_path):
    net = Strokes()
    net(torch.rand(3, 1, 48, 48))
    with pytest.raises(ValueError):
        to_bytes(net)
    net.eval()
    orig = tmp_path / "a.safetensors"
    save_file(net.state_dict(), orig)
    check = optical_model(orig, sha256(orig.read_bytes()).hexdigest())
    raw = to_bytes(check.net)
    assert len(raw) == 35448
    pin = sha256(raw).hexdigest()
    restored = from_bytes(raw, pin)
    assert to_bytes(restored.net) == raw
    assert torch.equal(restored.net.cross.weight, net.cross.weight)
    x = torch.rand(9, 1, 48, 48)
    assert torch.equal(restored.net(x), net(x))
    with pytest.raises(ValueError):
        from_bytes(raw[:-1] + bytes([raw[-1] ^ 1]), pin)
    with pytest.raises(ValueError):
        from_bytes(raw[:-1], sha256(raw[:-1]).hexdigest())
    with pytest.raises(ValueError):
        optical_model(orig, "0" * 64)
