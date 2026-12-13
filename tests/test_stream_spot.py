import numpy as np
from PIL import Image
import pytest
import torch
import random
from types import SimpleNamespace as Obj

from radial.stream_folio import Folio, Glyph
from radial.stream_spot import W, WIDTH, Finder, Locator, code, ink, objective
from research.stream_spot_data import matches, examples


def ch(alpha, r=18):
    return Glyph.from_image(Image.new("RGBA", (32, 32), (r, 0, 15, alpha)))


def test_exact_factor_distances_and_invisible_difference():
    assert np.array_equal(W @ W.T, np.eye(64))
    p, q = ch(0), ch(0, 19)
    assert np.array_equal(ink(p), ink(q))
    d = sum(not np.array_equal(a, b) for a, b in zip(code(p).reshape(4, 64), code(q).reshape(4, 64)))
    assert d > 0 and np.square(code(p) - code(q)).sum() == 2 * d


def test_support_and_gradients():
    torch.manual_seed(9)
    m = Finder()
    n = 114
    y = torch.randn(3, n, 256)
    q = torch.tensor([10, 6, n])
    lengths = torch.tensor([11, n - 2, n])
    z = m(y, q, lengths)
    targets = torch.tensor([[[1, 2], [3, 4]], [[10, 10], [-1, -1]], [[0, 33], [12, 13]]])
    loss, acc = objective(z, targets)
    for b in range(3):
        n0 = int(lengths[b])
        edge = int(q[b])
        entries = {
            (i, j) for i in range(n0) for j in range(i, min(n0, i + WIDTH)) if (i < edge) == (j < edge)
        }
        assert set(map(tuple, torch.isfinite(z[b]).nonzero().tolist())) == entries
        p = z[b].flatten().softmax(0).reshape(n, n)
        exact = sum(p[i, j] for i, j in targets[b] if i >= 0)
        assert torch.allclose(-loss[b], exact.log())
        assert bool(acc[b]) == any(i * n + j == int(p.argmax()) for i, j in targets[b].tolist())
    loss.mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    single = m(y[:1, :11], q[:1], lengths[:1])
    assert torch.allclose(single[0], z[0, :11, :11], atol=5e-6)


def test_no_projection_required_and_stable_first_tie():
    m = Finder()
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
    a, b = ch(13), ch(14)
    f = Locator(m, "ink")
    s = f.select(Folio((a, b)), Folio((a,)))
    assert (
        s.chosen.cells == (a,)
        and s.begin == 0
        and s.end == 1
        and s.probability == 0.25 == s.next_probability
    )
    assert s.chosen.cells[0].text is None
    assert matches("aba", "aa", "a") == [(0, 0), (2, 2), (3, 3), (4, 4)]
    assert matches("aaa", "a", "aa") == [(0, 1), (1, 2)]
    with pytest.raises(ValueError):
        f.select(Folio((b,) * 257))


def test_both_languages_and_whole_target_spans():
    for title in ("水", "paintings", "un-", "about face"):
        p = Obj(head=title, sections=[], pictures=[])
        questions = list(examples(p, 256, "火" if len(title) == 1 else "fire", random.Random(5)))
        assert {z for _, _, _, z in questions} == {0, 1}
        for q, doc, _, z in questions:
            assert matches(q, doc, title)
