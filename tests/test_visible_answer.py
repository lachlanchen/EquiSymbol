from itertools import combinations
from dataclasses import replace

import pytest
import torch
from equisymbol import answer_ink as ink
from radial.stream_folio import Glyph, Folio


def line(n):
    return Folio(
        tuple(
            Glyph(3, 2, bytes([29 * j, 12, 44, 255]) * 6, text=str(j)) for j in range(n)
        )
    )


def test_enumerated_repeated_answer_mass_gradient_and_mode():
    rng = torch.Generator().manual_seed(2)
    for n in range(1, 8):
        lengths = [n, max(1, n - 3), 1]
        s = torch.randn(
            len(lengths), n, 2, generator=rng, dtype=torch.float64, requires_grad=True
        )
        mask = torch.arange(n)[None] < torch.tensor(lengths)[:, None]
        loss = []
        index = []
        for j, m in enumerate(lengths):
            locations = list(combinations(range(m + 1), 2))
            whole = torch.stack([s[j, i, 0] + s[j, k - 1, 1] for i, k in locations])
            pred = ink.excerpt(line(m), s[j, :m])
            assert locations[whole.argmax()] == (pred.start, pred.stop)
            assert pred.mass == pytest.approx(float(whole.detach().softmax(-1).max()))
            index.extend((j, i, k) for i, k in locations[::2])
            loss.append(whole.logsumexp(0) - whole[::2].logsumexp(0))
        ref = torch.stack(loss).mean()
        got = ink.nll(s, mask, torch.tensor(index))
        torch.testing.assert_close(got, ref, atol=1e-12, rtol=0)
        torch.testing.assert_close(
            torch.autograd.grad(got, s)[0],
            torch.autograd.grad(ref, s)[0],
            atol=1e-12,
            rtol=0,
        )


def test_ieee_ties_close_early_and_remove_labels():
    z = torch.zeros(5, 2)
    z[3:, 1] = 3
    mark = ink.excerpt(line(5), z)
    assert (mark.start, mark.stop) == (0, 4)
    assert mark.glyphs.cells == line(4).strip_labels().cells
    z[1, 0] = float("nan")
    with pytest.raises(ValueError):
        ink.excerpt(line(5), z)
    with pytest.raises(ValueError):
        ink.samples(line(0))


def test_pixels_only_repeated_and_variable_lengths():
    x = line(6)
    u = ink.samples(x)
    v = ink.samples(
        Folio(tuple(replace(g, text="x", line=2, method="unused") for g in x.cells))
    )
    w = ink.samples(Folio(x.cells[::-1]))
    assert torch.equal(u, v)
    assert not torch.equal(u, w)
    for position in [True, False]:
        m = ink.Reader(position_only=position).eval()
        s = torch.stack((u, v, w))
        mask = torch.ones(s.shape[:2], dtype=torch.bool)
        first = m(s, mask)
        assert torch.equal(first[0], first[1])
        assert torch.equal(first[0], first[2]) == position
        short = m(s[:1, :2], mask[:1, :2])
        mask[0, 2:] = False
        torch.testing.assert_close(short, m(s, mask)[:1, :2], rtol=1e-5, atol=1e-6)
