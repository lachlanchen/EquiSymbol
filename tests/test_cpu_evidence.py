import torch
from equisymbol.cpu_evidence import grouped, lookup
from equisymbol.open_page import _measure
from equisymbol.visual_runs import expected


def test_grouped():
    g = torch.Generator().manual_seed(4827)
    x = torch.randn(45, 256, generator=g)
    keys = torch.randn(253, 256, generator=g)
    val = torch.randn(253, 128, generator=g)
    scale = torch.tensor(0.05)
    slots = torch.arange(len(keys))
    gaps = torch.arange(len(x)) % 5 == 1
    q = torch.tensor([0, 3, 10, 19, 3, 0, 165, 245, 2, 165, 0, 0, 0, 3, 12, 3, 3], dtype=torch.long)
    keep = torch.ones_like(q, dtype=torch.bool)
    keep[5] = keep[10] = False
    labels = q.masked_fill(~keep, -1).int().numpy()
    head, s = _measure(x, keys, val, scale, slots, gaps, 0.1, block=53)
    compact = lookup(s, keys, scale, q, keep)
    all_at_once, _, mean = grouped(x, keys, val, scale, slots, gaps, q, keep, 0.1, block=53)
    assert torch.equal(head, all_at_once[:3]) and torch.equal(s.mean, mean)
    assert torch.equal(compact, all_at_once[3:])
    assert torch.equal(compact[1], compact[-1]) and compact[0, gaps].eq(1).all()
    p = ((x @ keys.T) * scale).softmax(-1)
    p[gaps] = 0
    p[gaps, 0] = 1
    torch.testing.assert_close(compact, p[:, q].T * keep[:, None], rtol=1e-5, atol=2e-7)
    expected(labels, compact.numpy())
