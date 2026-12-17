from itertools import product
from dataclasses import replace

import numpy as np
import pytest
import torch
from radial.stream_folio import Glyph, Folio
from equisymbol.glyph_links import (
    ends,
    links_of,
    Exchange,
    Linked,
    Composer,
    LinkedWriter,
    EDGES,
    SCALES,
)


def slow(x):
    out = np.full((len(x), EDGES), -1, dtype=np.int16)
    for c, w in enumerate(SCALES):
        for i in range(w - 1, len(x)):
            hits = [j for j in range(w - 1, len(x)) if x[j + 1 - w : j + 1] == x[i + 1 - w : i + 1]]
            if hits[0] < i:
                out[i, 2 * c] = hits[0]
            if hits[-1] > i:
                out[i, 2 * c + 1] = hits[-1]
    return out


def test_all_short_pages():
    for length in range(11):
        for x in product((2, 7), repeat=length):
            actual = ends(np.asarray(x, dtype=np.int32))
            np.testing.assert_array_equal(actual, slow(x))


def test_long_renaming():
    rng = np.random.default_rng(6567)
    a = rng.integers(0, 5, 4096)
    a[16:2004] = a[2032:4020]
    b = np.array([-123, 51, 256**5, 2, -16777215])[a]
    np.testing.assert_array_equal(ends(a), ends(b))
    assert ends(a)[23, -1] >= 2039
    assert ends(np.zeros(4096, dtype=np.uint64))[-1, -2] == 7
    for bad in (np.zeros(4097, int), np.zeros((8, 2), int), np.array([0.1, 1.0])):
        with pytest.raises(ValueError):
            ends(bad)


def test_raw_shapes():
    g = Glyph(3, 4, b"\x01\x02\x03\x04" * 12, text="x")
    h = replace(g, text="y", line=1)
    r = replace(g, width=4, height=3)
    assert g.rgba == h.rgba == r.rgba
    np.testing.assert_array_equal(links_of((g, h, r, g)), slow((1, 1, 2, 1)))


def test_injection_and_padding():
    torch.manual_seed(71)
    base = Composer()
    obs = torch.randn(2, 16, 384)
    lens = torch.tensor([13, 7])
    links = torch.stack([torch.from_numpy(ends(np.ones(16, int)))] * 2)
    links[0, 0] = torch.tensor([1000] * 8)
    orig = base.encode(obs, lens)
    for arm in ("present", "linked"):
        net = Linked.extend(base, arm)
        result = net.encode(obs, lens, links)
        for a, b in zip(orig, result, strict=True):
            assert torch.equal(a, b)
        net.exchange.update.weight.data.normal_(0, 0.02)
        z = net.encode(obs, lens, links)
        assert not torch.equal(z.keys, orig.keys)
        z.keys[1, :, :7].square().sum().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.exchange.parameters())
        one = net.encode(obs[1:, :8], lens[1:], links[1:, :8])
        torch.testing.assert_close(z.keys[1, :, :7], one.keys[0, :, :7], atol=2e-6, rtol=1e-5)


def test_only_remote_observation_changes():
    torch.manual_seed(74)
    local = torch.randn(1, 9, 128)
    links = torch.from_numpy(ends([0, 1, 2, 3, 0, 5, 6, 7, 0])).unsqueeze(0)
    shifted = links.clone()
    shifted[0, 0, 1] = 4
    lengths = torch.tensor([9])
    for arm in ("present", "linked"):
        layer = Exchange(arm)
        layer.update.weight.data.normal_(0, 0.02)
        f = layer(local, links, lengths)
        h = layer(local, shifted, lengths)
        assert torch.equal(f[:, 1:], h[:, 1:])
        assert torch.equal(f[:, 0], h[:, 0]) == (arm == "present")
        assert torch.equal(f[:, 2], local[:, 2])


def test_interleaved_mark_generation(monkeypatch):
    from equisymbol import glyph_links as q

    glyphs = [Glyph(32, 32, bytes([n, 0, 254, 255]) * 1024) for n in range(7)]
    torch.manual_seed(7)
    camera = torch.nn.Identity().eval()
    memory = torch.randn(len(glyphs), 384)
    monkeypatch.setattr(q, "optical", lambda eye, x: memory[[glyphs.index(c) for c in x]])
    net = Linked("linked").eval()
    net.exchange.update.weight.data.normal_(0, 0.01)
    writer = LinkedWriter(net, camera, glyphs[:3])
    ask = [
        Folio(tuple(glyphs[i] for i in ids))
        for ids in ((4, 5, 6, 4, 5), (3, 3, 4, 6, 3, 3), (6, 5, 4, 3))
    ]
    result = list(writer.replies(ask))
    assert [r.ink.fingerprint for r in result] == [writer.write(x).ink.fingerprint for x in ask]
    for source, r in zip(ask, result, strict=True):
        assert writer.write(source).stop == r.stop
        assert all(c in glyphs for c in r.ink.cells)
