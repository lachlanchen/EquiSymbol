"""CPU checks of memory layout and the optical identity for a new question."""

import pytest
import torch

from equisymbol.page_inquiries import PER_SLOT, _views


def test_packet():
    for n in range(64, 961, 64):
        m = torch.zeros(n * PER_SLOT, dtype=torch.uint8)
        k, z, s, h = _views(m)
        k.fill_(-0.5)
        s.fill_(2)
        h.fill_(True)
        z.fill_(0.25)
        snap = m.clone()
        m.zero_()
        a, b, c, d = _views(snap)
        assert a.shape == (n, 256) and (a == -0.5).all()
        assert b.shape == (2, n) and (b == 0.25).all()
        assert c.shape == (3, n) and (c == 2).all()
        assert d.shape == (n,) and d.all()
        assert snap.nbytes == sum(z.nbytes for z in (a, b, c, d))
    for bad in (0, 1, PER_SLOT * 63, PER_SLOT * 1024):
        with pytest.raises(ValueError):
            _views(torch.empty(bad, dtype=torch.uint8))


def test_query_without_page_by_alphabet_storage():
    generator = torch.Generator().manual_seed(61733)
    for n in (63, 64, 127, 128):
        q = torch.tensor([17, 4, 2, 17])
        table = torch.randn((39, 256), generator=generator, dtype=torch.float64)
        key = torch.randn((n, 256), generator=generator, dtype=torch.float64)
        logits = key @ table.T
        hi = logits.max(1).values[:, None]
        z = (logits - hi).exp().sum(1, keepdim=True)
        restored = (key @ table[q].T - hi).exp() / z
        torch.testing.assert_close(restored, logits.softmax(1)[:, q], rtol=1e-11, atol=1e-12)
        assert torch.equal(restored[:, 0], restored[:, 3])
