import torch
from torch.nn.functional import pad

from radial.ilm.ink import SIZE
from radial.ilm.point import (
    MAX_SPAN,
    MAX_KEY,
    Point,
    Field,
    Request,
    frame,
    loss,
    indices,
    decode,
    slides,
)


def test_geometry():
    from math import sqrt

    h = frame(dtype=torch.float64)
    assert torch.allclose(h @ h.T, torch.eye(32, dtype=h.dtype), atol=1.0e-14)
    assert torch.allclose(torch.pdist(h), torch.full((496,), sqrt(2), dtype=h.dtype), atol=1.0e-14)
    a, b = Point(), Point(True)
    n = sum(x.numel() for x in a.parameters())
    assert sum(x.numel() for x in b.parameters()) - n == 2 * 32**2 and n + 2 * 32**2 < 150000


def test_starts_against_quadratic_search():
    torch.manual_seed(1)
    lines = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 2, -1, -1], [1, 1, 2, 2, 2, 2, 2, 2, 2, 2]])
    sizes = torch.tensor([[1, 4, 19], [6, 3, 24]])
    s = torch.rand(2, 3, 10, MAX_KEY) * 2 - 1
    y = slides(s, lines, sizes)
    for b in range(2):
        for q in range(3):
            for i, label in enumerate(lines[b].tolist()):
                n = int(sizes[b, q])

                def dots(diff):
                    return [
                        float(s[b, q, k, j])
                        if i <= (k := i + j + diff) < 10 and label >= 0 and int(lines[b, k]) == label
                        else 0
                        for j in range(n)
                    ]

                zero, a, c = dots(0), dots(-1), dots(1)
                p = y[b, q, i]
                assert p[:n].tolist() == zero
                assert p[MAX_KEY : MAX_KEY + n].tolist() == [max(t) for t in zip(zero, a, c)]
                for z, k in ((a, -6), (c, -5)):
                    best = max(sum(zero[:r] + z[r:]) for r in range(n + 1)) / n
                    assert abs(float(p[k]) - best) < 1.0e-6


def test_all_heads_grad_and_logits():
    torch.manual_seed(123)
    a, b = Point(), Point(True)
    b.load_state_dict(dict(a.state_dict(), axes=a.axes))
    page = torch.randint(256, (2, 10, SIZE), dtype=torch.uint8)
    lines = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1], [3, 3, 3, 3, 4, 4, 7, -1, -1, -1]])
    f = Field(page, lines)
    q = Request(
        torch.randint(256, (2, 3, 24, SIZE), dtype=torch.uint8), torch.tensor([[3, 10, 24], [1, 7, 8]])
    )
    base = a(f, q).logits
    assert base.shape == (2, 3, 2, 10 * 32 + 1) and base.equal(b(f, q).logits)
    assert int(torch.isfinite(base[0, 0, 1]).sum()) == 21 + 10 + 1
    assert int(torch.isfinite(base[1, 0, 0]).sum()) == 10 + 3 + 1 + 1
    targets = torch.tensor(
        [[[0, 3], [2 * 32 + 1, 6 * 32 + 2], [-2, -2]], [[1, 64], [4 * 32, -1], [-1, -2]]]
    )
    for x in (a, b):
        train = loss(x(f, q).logits, targets)
        assert train.isfinite()
        train.backward()
        assert all(w.grad is not None and w.grad.isfinite().all() for w in x.parameters())
    assert decode(63) == (1, 32) and decode(-2) is None
    absent = a(Field(page, torch.full_like(lines, -1)), q)
    assert (indices(absent.logits) == -2).all()
    assert (loss(absent.logits, torch.full_like(targets, -2)) == 0).item()
    # Adding right padding and changing ink beyond either length cannot influence an address.
    wider = Field(pad(page, (0, 0, 0, 4), value=155), pad(lines, (0, 4), value=-1))
    change = q.glyphs.clone()
    change[torch.arange(MAX_KEY) >= q.lengths[..., None]] = 2
    y = a(wider, Request(change, q.lengths)).logits
    torch.testing.assert_close(y[..., : 10 * MAX_SPAN], base[..., :-1], atol=1.0e-5, rtol=1.0e-5)
    torch.testing.assert_close(y[..., -1], base[..., -1], atol=1.0e-5, rtol=1.0e-5)
