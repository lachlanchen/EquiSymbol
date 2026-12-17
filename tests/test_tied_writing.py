"""Weight identity, transfer and role separation in the bidirectional writer."""

from copy import deepcopy
from hashlib import sha256
import pytest
import torch
from radial.ilm import checkpoint
from radial.stream_visible_reply import Canvas, BEGIN, INK
from radial.stream_visual_encoder import Names
from equisymbol import tied_writing as t


def fixture():
    torch.manual_seed(43)
    bank = checkpoint.read_pictures(checkpoint.BANK, file=checkpoint.FILES / "paint.u8")
    return t.new(bank), bank


def sample():
    x = torch.randn((2, 16, 384))
    r = torch.zeros(2, 16, dtype=torch.long)
    r[:, -4:] = 16
    c = Canvas(
        torch.rand((2, 3, 3, 256)), torch.tensor([[BEGIN, INK, INK]] * 2), torch.tensor([[0, 1, 2]] * 2)
    )
    return x, r, c


def test_one_gradient_two_uses():
    model, _ = fixture()
    # Untie the bases for this comparison only. Both get exactly the same values.
    separate = deepcopy(model)
    separate.page.sources = deepcopy(separate.page.sources)
    x, r, c = sample()
    for k in (model, separate):
        mem = k.encode(x, r)
        y = k.decode(mem, c)[0]
        (y[..., 12].square().mean() + mem.visible[:, :, 8].abs().mean()).backward()
    for i, layer in enumerate(model.layers):
        for key in t.BODY:
            g = getattr(layer, key).weight.grad
            a = getattr(separate.layers[i], key).weight.grad
            b = getattr(separate.page.sources[i], key).weight.grad
            assert a.abs().sum() > 0 and b.abs().sum() > 0
            torch.testing.assert_close(g, a + b, atol=1e-7, rtol=1e-5)
    with pytest.raises(ValueError):
        t.check(separate)


def test_bidirectional_page_causal_reply():
    model, _ = fixture()
    x, r, c = sample()
    mem = model.encode(x, r)
    baseline = model.decode(mem, c)[0]
    x[:, 8:12] *= -1
    assert not torch.equal(model.encode(x, r).visible[:, 0], mem.visible[:, 0])
    x[:, 8:12] *= -1
    x[:, -4:] += 2.0
    torch.testing.assert_close(model.encode(x, r).visible[:, :12], mem.visible[:, :12])
    c.ink[:, 2] = 0
    second = model.decode(mem, c)[0]
    assert torch.equal(second[:, :2], baseline[:, :2])
    assert not torch.equal(second[:, 2], baseline[:, 2])


def test_adapted_form_and_original():
    model, _ = fixture()
    x = torch.randn(1, 2, t.WIDTH)
    part = model.page.layers[2].qkv
    layer = model.layers[2].qkv
    original = layer(x)
    assert torch.equal(part(x, layer), original)
    torch.nn.init.normal_(part.up.weight, std=0.1)
    torch.testing.assert_close(part(x, layer), original + part.up(part.down(x)), rtol=3e-5, atol=3e-6)
    assert torch.equal(layer(x), original)


def test_independent_copy_before_and_after_restore():
    model, bank = fixture()
    raw = t.pack(model)
    digest = sha256(raw).hexdigest()
    with pytest.raises(ValueError):
        t.restore(raw + b"0", digest, bank)
    copy = t.restore(raw, digest, bank)
    assert sum(p.numel() for p in Names().parameters()) == 460117
    assert t.check(copy) == t.check(model)
    x, r, c = sample()
    with torch.no_grad():
        a = copy.decode(copy.encode(x, r), c)[0]
        b = model.decode(model.encode(x, r), c)[0]
        assert torch.equal(a, b)
    assert all(id(c) != id(d) for c, d in zip(copy.layers, model.layers, strict=True))


def test_transfer_on_fixed_memory():
    model, bank = fixture()
    source = t.Writer(canvas=t.small_pen.model.glyph_law.Shared(bank))
    proof = t.inherit(model, source)
    assert proof["orthogonality"] < 1e-6
    assert 0 < proof["loss"] < proof["total"]
    x, r, c = sample()
    with torch.no_grad():
        mem = source.encode(x, r)
        b = source.decode(mem, c)[0]
        assert torch.equal(b, model.decode(mem, c)[0])
        # Holding the memory fixed isolates every other part of the writer.
        for k, v in model.state_dict().items():
            if not k.startswith("page."):
                assert torch.equal(v, source.state_dict()[k])
