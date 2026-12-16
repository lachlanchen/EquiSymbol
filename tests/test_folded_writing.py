"""Structural and numerical checks, with disposable weights and original painting assets."""

from copy import deepcopy
from hashlib import sha256
from dataclasses import replace
from itertools import combinations
import pytest
import torch
from torch import nn

from test_visual_language import files, system  # noqa: F401
from radial.stream_visible_reply import Canvas, GLYPH, TURN, PAD, SOURCE_PAD
from equisymbol import folded_writing as w


@pytest.fixture(scope="module")
def bank():
    c = w.checkpoint
    return c.read_pictures(c.BANK, file=c.FILES / "paint.u8")


@pytest.fixture
def net(system, bank):  # noqa: F811
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(101)
        return w.new(system.context, bank)


def inputs():
    return torch.randn(2, 12, 384), torch.tensor(
        [[1] + [0] * 11, [2] + [0] * 7 + [3] + [0] * 2 + [SOURCE_PAD]]
    )


def past():
    return Canvas(
        torch.rand(2, 7, 3, 256),
        torch.tensor([[1, 0, 2, 0, 0, 0, 4], [1, 0, 0, 0, 0, 2, 0]]),
        torch.ones((2, 7), dtype=torch.long),
    )


def test_source_gradients(net):
    a = net.page
    enc = a.request.encoder
    x, roles = inputs()
    valid = roles != SOURCE_PAD
    tags = torch.where(roles == 0, GLYPH, torch.where(valid, TURN, PAD))
    fields = torch.randn(2, 12, 128, requires_grad=True)
    old = enc(x, tags, features=fields.detach(), attend=valid)
    new = a(x, tags, features=fields, attend=valid)
    assert torch.equal(old, new)
    (new * torch.randn_like(old)).sum().backward()
    assert fields.grad.abs().max() > 0
    assert all(z.up.weight.grad.abs().max() > 0 for z in a.adapters)
    assert all(p.grad is None for p in enc.parameters())
    assert not set(enc.parameters()) & set(net.parameters())
    assert torch.equal(enc(x, tags, features=fields.detach(), attend=valid), old)


def independent(net):
    # Expand all shared matrices to eight separately trained blocks.
    cfg = net.cfg
    out = deepcopy(net)
    out.layers = nn.ModuleList(w.Layer(cfg, i % 2 == 0) for i in range(8))
    for site, copy in zip(net.layers, out.layers, strict=True):
        for key, destination in copy.named_children():
            destination.load_state_dict(getattr(site, key).state_dict())
    return out


def test_untied_identity_and_adjoint(net):
    x, r = inputs()
    y = past()
    other = independent(net)
    a = net.decode(net.encode(x, r), y)[0]
    b = other.decode(other.encode(x, r), y)[0]
    assert torch.equal(a, b)
    u = torch.randn_like(a)
    (a * u).sum().backward()
    (b * u).sum().backward()
    for parity, owner in enumerate(net.layers[:2]):
        for name in w.MATRICES + (w.CROSS if owner.with_page else ()):
            folded = getattr(owner, name).weight.grad
            expected = sum(getattr(z, name).weight.grad for z in other.layers[parity::2])
            torch.testing.assert_close(folded, expected, rtol=1e-5, atol=1e-5)
    for i, layer in enumerate(net.layers):
        torch.testing.assert_close(layer.norm.weight.grad, other.layers[i].norm.weight.grad)


@torch.no_grad()
def test_independent_history(net):
    memory = net.encode(*inputs())
    history = past()
    full, _ = net.decode(memory, history)
    incremental = []
    state = None
    for j in range(7):
        x, state = net.decode(
            memory, Canvas(*(v[:, j : j + 1] for v in history)), past=state, cache=True
        )
        assert len(state) == 8
        assert len({z[0].data_ptr() for z in state}) == 8
        assert all(k.size(2) == v.size(2) == j + 1 for k, v in state)
        incremental.append(x)
    torch.testing.assert_close(full, torch.cat(incremental, 1), rtol=2e-5, atol=3e-6)


def test_optimal_bound():
    layer = w.Layer(replace(w.CFG, hidden=9), False)
    keep = w.channels(layer, 4)
    a, b = layer.gate.weight.double().chunk(2)
    scores = (a.norm(dim=1) * b.norm(dim=1) * layer.finish.weight.double().norm(dim=0)).tolist()
    opt = min(sum(scores[i] for i in s) for s in combinations(range(9), 5))
    assert sum(x for i, x in enumerate(scores) if i not in keep.tolist()) == opt
    with torch.no_grad():
        layer.gate.weight.zero_()
    assert w.channels(layer, 4).tolist() == list(range(4))


def test_inheritance_and_roundtrip(net, bank, system, files, tmp_path):  # noqa: F811
    teacher = w.Writer(canvas=w.small_pen.model.glyph_law.Shared(bank))
    picked = w.inherit(net, teacher)
    assert [len(v) for v in picked] == [512, 512]
    for i in range(8):
        assert torch.equal(net.layers[i].norm.weight, teacher.layers[i].norm.weight)
        parent = teacher.layers[w.START[i % 2]]
        k = picked[i % 2]
        assert torch.equal(net.layers[i].gate.weight, parent.gate.weight[k + [j + 1024 for j in k]])
    dest = tmp_path / "new.safetensors"
    blob = w.pack(net)
    dest.write_bytes(blob)
    digest = sha256(blob).hexdigest()
    restored = w.FoldedWriting.load(*files[:2], dest, digest)
    c = restored.inventory()
    assert c["writer"] == 4207846 and c["total"] == 16377335 + 247220 + 4207846
    assert 4 * c["total"] == c["learned_bytes"]
    assert c["locked"]
    ink = restored.writer.writer.model
    assert w.unique(ink) == len(net.state_dict())
    assert ink.page.request.encoder is restored.context.layer.encoder
    assert restored.writer.writer.camera is restored.context.eye
    assert all(torch.equal(val, net.state_dict()[key]) for key, val in ink.state_dict().items())
    with pytest.raises(ValueError):
        w.restore(blob, "e" * 64, system.context, bank)
    net.page.request = w.Source(system.context.layer.encoder, "f" * 64)
    other = w.pack(net)
    with pytest.raises(ValueError):
        w.restore(other, sha256(other).hexdigest(), system.context, bank)
